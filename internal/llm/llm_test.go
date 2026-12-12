package llm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(request *http.Request) (*http.Response, error) {
	return f(request)
}

func captureServer(t *testing.T, status int, response string) (*httptest.Server, *map[string]any, *string, *string) {
	t.Helper()
	payload := map[string]any{}
	var path, auth string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path = r.URL.Path
		auth = r.Header.Get("Authorization")
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &payload)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, response)
	}))
	t.Cleanup(server.Close)
	return server, &payload, &path, &auth
}

func TestResponsesClientRequestShape(t *testing.T) {
	server, payload, path, auth := captureServer(t, 200, `{"output_text":"analysis output"}`)
	client := NewResponsesClient(server.URL+"/v1/", "secret", "subq-savant-latest")

	max := 123
	text, err := client.Complete(
		context.Background(), "system rules", "research input",
		CompletionOptions{MaxOutputTokens: &max},
	)
	if err != nil {
		t.Fatal(err)
	}
	if text != "analysis output" {
		t.Fatalf("unexpected text: %q", text)
	}
	if *path != "/v1/responses" {
		t.Fatalf("unexpected path: %q", *path)
	}
	if *auth != "Bearer secret" {
		t.Fatalf("unexpected authorization: %q", *auth)
	}
	want := map[string]any{
		"model":             "subq-savant-latest",
		"instructions":      "system rules",
		"input":             "research input",
		"max_output_tokens": float64(123),
	}
	for key, value := range want {
		if (*payload)[key] != value {
			t.Fatalf("payload[%q] = %#v, want %#v", key, (*payload)[key], value)
		}
	}
	if _, present := (*payload)["text"]; present {
		t.Fatal("text.format must be omitted unless JSON mode is requested")
	}
}

func TestResponsesClientRetriesTransientTransportError(t *testing.T) {
	attempts := 0
	client := NewResponsesClient("https://subq.example/v1", "secret", "model")
	client.Backoff = 0
	client.HTTPClient = &http.Client{Transport: roundTripFunc(func(request *http.Request) (*http.Response, error) {
		attempts++
		if attempts == 1 {
			return nil, io.ErrUnexpectedEOF
		}
		return &http.Response{
			StatusCode: 200,
			Status:     "200 OK",
			Header:     http.Header{},
			Body:       io.NopCloser(strings.NewReader(`{"output_text":"recovered"}`)),
			Request:    request,
		}, nil
	})}

	text, err := client.Complete(context.Background(), "sys", "input", CompletionOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if text != "recovered" || attempts != 2 {
		t.Fatalf("unexpected result: %q after %d attempts", text, attempts)
	}
}

func TestResponsesClientDoesNotRetryClientErrors(t *testing.T) {
	attempts := 0
	client := NewResponsesClient("https://subq.example/v1", "secret", "model")
	client.Backoff = 0
	client.HTTPClient = &http.Client{Transport: roundTripFunc(func(request *http.Request) (*http.Response, error) {
		attempts++
		return &http.Response{
			StatusCode: 404,
			Status:     "404 Not Found",
			Header:     http.Header{},
			Body:       io.NopCloser(strings.NewReader(`{}`)),
			Request:    request,
		}, nil
	})}

	if _, err := client.Complete(context.Background(), "sys", "input", CompletionOptions{}); err == nil {
		t.Fatal("expected an error")
	}
	if attempts != 1 {
		t.Fatalf("client errors must not be retried, got %d attempts", attempts)
	}
}

func TestFullResponsesEndpointIsNotDuplicated(t *testing.T) {
	server, _, path, _ := captureServer(t, 200, `{"output_text":"ok"}`)
	client := NewResponsesClient(server.URL+"/v1/responses", "secret", "model")
	if _, err := client.Complete(context.Background(), "sys", "input", CompletionOptions{}); err != nil {
		t.Fatal(err)
	}
	if *path != "/v1/responses" {
		t.Fatalf("unexpected path: %q", *path)
	}
}

func TestProviderLimitOmitsMaxOutputTokens(t *testing.T) {
	server, payload, _, _ := captureServer(t, 200, `{"output_text":"ok"}`)
	client := NewResponsesClient(server.URL, "secret", "model")
	if _, err := client.Complete(context.Background(), "sys", "input", CompletionOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, present := (*payload)["max_output_tokens"]; present {
		t.Fatal("max_output_tokens must be omitted when no cap is set")
	}
}

func TestJSONModeRequestsJSONObject(t *testing.T) {
	server, payload, _, _ := captureServer(t, 200, `{"output_text":"{}"}`)
	client := NewResponsesClient(server.URL, "secret", "model")
	if _, err := client.Complete(context.Background(), "sys", "input", CompletionOptions{JSONMode: true}); err != nil {
		t.Fatal(err)
	}
	text, _ := (*payload)["text"].(map[string]any)
	format, _ := text["format"].(map[string]any)
	if format["type"] != "json_object" {
		t.Fatalf("unexpected text.format: %#v", (*payload)["text"])
	}
}

func TestNotFoundIsActionable(t *testing.T) {
	server, _, _, _ := captureServer(t, 404, `{"error":"not found"}`)
	client := NewResponsesClient(server.URL+"/v1", "secret", "model")
	_, err := client.Complete(context.Background(), "sys", "input", CompletionOptions{})
	if err == nil || !strings.Contains(err.Error(), "HTTP 404") ||
		!strings.Contains(err.Error(), "TRAWL_LLM_BASE_URL") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestJSONModeBadRequestExplainsFormat(t *testing.T) {
	server, _, _, _ := captureServer(t, 400, `{"error":"bad format"}`)
	client := NewResponsesClient(server.URL, "secret", "model")
	_, err := client.Complete(context.Background(), "sys", "input", CompletionOptions{JSONMode: true})
	if err == nil || !strings.Contains(err.Error(), "JSON mode") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestResponseTextExtractsOutputItems(t *testing.T) {
	data := map[string]any{
		"output": []any{
			map[string]any{"type": "reasoning", "content": []any{}},
			map[string]any{
				"type": "message",
				"content": []any{
					map[string]any{"type": "output_text", "text": "first "},
					map[string]any{"type": "output_text", "text": "second"},
				},
			},
		},
	}
	text, err := ResponseText(data)
	if err != nil {
		t.Fatal(err)
	}
	if text != "first second" {
		t.Fatalf("unexpected text: %q", text)
	}
}

func TestResponseTextMissingIsExplicitError(t *testing.T) {
	_, err := ResponseText(map[string]any{"output": []any{}})
	if err == nil || !strings.Contains(err.Error(), "no output text") {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(err.Error(), "top-level keys: [output]") {
		t.Fatalf("error should describe the response shape: %v", err)
	}
}

func TestResponseTextSupportsChatCompletionsShape(t *testing.T) {
	text, err := ResponseText(map[string]any{
		"choices": []any{
			map[string]any{"message": map[string]any{"content": "chat output"}},
		},
	})
	if err != nil || text != "chat output" {
		t.Fatalf("unexpected result: %q, %v", text, err)
	}
}

func TestResponseTextReportsRefusal(t *testing.T) {
	_, err := ResponseText(map[string]any{
		"output": []any{
			map[string]any{
				"type": "message",
				"content": []any{
					map[string]any{"type": "refusal", "refusal": "I cannot help with that."},
				},
			},
		},
	})
	if err == nil || !strings.Contains(err.Error(), "refused") ||
		!strings.Contains(err.Error(), "cannot help") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestResponseTextReportsIncompleteReason(t *testing.T) {
	_, err := ResponseText(map[string]any{
		"status":             "incomplete",
		"incomplete_details": map[string]any{"reason": "max_output_tokens"},
		"output":             []any{},
	})
	if err == nil || !strings.Contains(err.Error(), "max_output_tokens") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestResponseTextReportsTokenUsage(t *testing.T) {
	_, err := ResponseText(map[string]any{
		"status":             "incomplete",
		"incomplete_details": map[string]any{"reason": "max_output_tokens"},
		"usage": map[string]any{
			"output_tokens":         float64(1200),
			"output_tokens_details": map[string]any{"reasoning_tokens": float64(1200)},
		},
		"output": []any{},
	})
	if err == nil || !strings.Contains(err.Error(), "output tokens: 1200") ||
		!strings.Contains(err.Error(), "reasoning tokens: 1200") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestGetClientRequiresCredentials(t *testing.T) {
	t.Setenv("TRAWL_LLM_BASE_URL", "")
	t.Setenv("TRAWL_LLM_API_KEY", "")
	if _, err := GetClient("", "auto"); err == nil ||
		!strings.Contains(err.Error(), "no long-context model configured") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestGetClientUsesConfiguredEndpoint(t *testing.T) {
	t.Setenv("TRAWL_LLM_BASE_URL", "https://subq.example/v1")
	t.Setenv("TRAWL_LLM_API_KEY", "token")
	client, err := GetClient("subq-savant-latest", "subq")
	if err != nil {
		t.Fatal(err)
	}
	responses, ok := client.(*ResponsesClient)
	if !ok {
		t.Fatalf("expected ResponsesClient, got %T", client)
	}
	if responses.EndpointURL != "https://subq.example/v1/responses" {
		t.Fatalf("unexpected endpoint: %q", responses.EndpointURL)
	}
}
