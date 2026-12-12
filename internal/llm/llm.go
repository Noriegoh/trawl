// Package llm provides model access through the OpenAI-compatible Responses
// API. SubQ Savant uses the same /responses interface; there is no
// SubQ-specific SDK dependency. A missing endpoint is an error: the pipeline
// never silently substitutes extraction or a shorter-context model.
package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

// CompletionOptions controls one model request.
type CompletionOptions struct {
	// MaxOutputTokens caps generated tokens. Nil leaves the limit to the
	// endpoint (the "provider limit" behavior used for deep analysis).
	MaxOutputTokens *int
	// JSONMode asks the endpoint for a JSON object response.
	JSONMode bool
}

// Client is the model interface used by every pipeline stage.
type Client interface {
	Model() string
	Complete(ctx context.Context, system, user string, opts CompletionOptions) (string, error)
}

// LLMError is a configured endpoint failing to complete a request.
type LLMError struct{ Msg string }

func (e *LLMError) Error() string { return e.Msg }

func errorf(format string, args ...any) error {
	return &LLMError{Msg: fmt.Sprintf(format, args...)}
}

// ResponsesClient is a minimal Responses API client using net/http.
type ResponsesClient struct {
	BaseURL     string
	EndpointURL string
	APIKey      string
	ModelName   string
	HTTPClient  *http.Client
}

// NewResponsesClient resolves the endpoint once. A base URL may be either the
// API root (commonly ending in /v1) or the full /responses URL.
func NewResponsesClient(baseURL, apiKey, model string) *ResponsesClient {
	baseURL = strings.TrimRight(baseURL, "/")
	endpoint := baseURL
	if !strings.HasSuffix(baseURL, "/responses") {
		endpoint = baseURL + "/responses"
	}
	return &ResponsesClient{
		BaseURL:     baseURL,
		EndpointURL: endpoint,
		APIKey:      apiKey,
		ModelName:   model,
		HTTPClient:  &http.Client{Timeout: 600 * time.Second},
	}
}

// Model is the configured model name.
func (c *ResponsesClient) Model() string { return c.ModelName }

// Complete sends one Responses API request.
func (c *ResponsesClient) Complete(
	ctx context.Context,
	system, user string,
	opts CompletionOptions,
) (string, error) {
	payload := map[string]any{
		"model":        c.ModelName,
		"instructions": system,
		"input":        user,
	}
	if opts.MaxOutputTokens != nil {
		payload["max_output_tokens"] = *opts.MaxOutputTokens
	}
	if opts.JSONMode {
		payload["text"] = map[string]any{
			"format": map[string]any{"type": "json_object"},
		}
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.EndpointURL, bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+c.APIKey)

	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return "", errorf("could not reach the Responses API: %v", err)
	}
	defer resp.Body.Close()
	responseBody, readErr := io.ReadAll(resp.Body)
	if readErr != nil {
		return "", errorf("could not read the Responses API response: %v", readErr)
	}
	if resp.StatusCode >= 400 {
		switch {
		case resp.StatusCode == http.StatusNotFound:
			return "", errorf(
				"Responses API returned HTTP 404. Check TRAWL_LLM_BASE_URL: " +
					"use the API base (usually ending in /v1), or provide the " +
					"full /responses URL. trawl sends POST to that Responses endpoint.",
			)
		case opts.JSONMode && resp.StatusCode == http.StatusBadRequest:
			return "", errorf(
				"Responses API returned HTTP 400 for JSON mode. Check the " +
					"model and whether the endpoint supports text.format " +
					"json_object.",
			)
		default:
			return "", errorf(
				"Responses API returned HTTP %d (%s). Check the endpoint, "+
					"model name, and API access.",
				resp.StatusCode, http.StatusText(resp.StatusCode),
			)
		}
	}

	var data map[string]any
	if err := json.Unmarshal(responseBody, &data); err != nil {
		return "", errorf("invalid Responses API response: %v", err)
	}
	text, err := ResponseText(data)
	if err != nil {
		return "", errorf("invalid Responses API response: %v", err)
	}
	return text, nil
}

// ResponseText extracts text from Responses API output, including endpoints
// that omit the output_text convenience field.
func ResponseText(data map[string]any) (string, error) {
	if text, ok := data["output_text"].(string); ok && text != "" {
		return text, nil
	}
	var chunks []string
	output, _ := data["output"].([]any)
	for _, rawItem := range output {
		item, ok := rawItem.(map[string]any)
		if !ok {
			continue
		}
		content, _ := item["content"].([]any)
		for _, rawContent := range content {
			part, ok := rawContent.(map[string]any)
			if !ok {
				continue
			}
			kind, _ := part["type"].(string)
			text, _ := part["text"].(string)
			if (kind == "output_text" || kind == "text") && text != "" {
				chunks = append(chunks, text)
			}
		}
	}
	if len(chunks) > 0 {
		return strings.Join(chunks, ""), nil
	}
	return "", fmt.Errorf("Responses API response contained no output text")
}

// GetClient resolves a Responses API endpoint; it never downgrades to a local
// model. "subq" and "openai" both use the configured endpoint, and "auto"
// fails clearly when credentials are absent.
func GetClient(model, backend string) (Client, error) {
	if model == "" {
		model = env("TRAWL_LLM_MODEL")
	}
	if model == "" {
		model = "subq-savant-latest"
	}
	baseURL := env("TRAWL_LLM_BASE_URL")
	apiKey := env("TRAWL_LLM_API_KEY")

	switch backend {
	case "", "auto", "subq", "openai":
	default:
		return nil, fmt.Errorf("unknown model backend %q", backend)
	}
	if backend == "" {
		backend = "auto"
	}
	if baseURL == "" || apiKey == "" {
		if backend == "auto" {
			return nil, fmt.Errorf(
				"no long-context model configured; set TRAWL_LLM_BASE_URL and " +
					"TRAWL_LLM_API_KEY (and TRAWL_LLM_MODEL if needed)",
			)
		}
		return nil, fmt.Errorf(
			"backend %q needs TRAWL_LLM_BASE_URL and TRAWL_LLM_API_KEY", backend,
		)
	}
	return NewResponsesClient(baseURL, apiKey, model), nil
}

func env(name string) string { return strings.TrimSpace(os.Getenv(name)) }
