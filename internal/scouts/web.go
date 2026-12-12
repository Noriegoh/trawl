// Web search requires a key: search engines block unauthenticated
// programmatic access. TAVILY_API_KEY enables this scout; arXiv, Wikipedia,
// Semantic Scholar, and GitHub need no key.
package scouts

import (
	"bytes"
	"encoding/json"
	"errors"
	"html"
	"net/http"
	"os"
	"regexp"
	"strings"
	"time"

	"github.com/Noriegoh/trawl/internal/records"
)

// tavilyURL is a variable so tests can point it at a local server.
var tavilyURL = "https://api.tavily.com/search"

type tavilyResult struct {
	URL   string
	Title string
}

// WebScout searches the web with Tavily and extracts relevant page sentences.
func WebScout(question string, ctx *Context) ([]*records.Evidence, error) {
	apiKey := os.Getenv("TAVILY_API_KEY")
	if apiKey == "" {
		return nil, errors.New("web scout needs TAVILY_API_KEY (arxiv/wikipedia need no key)")
	}
	terms := Keywords(question)
	anchor := ctx.Anchor
	if len(anchor) == 0 {
		anchor = terms
	}
	query := strings.Join(firstN(anchor, 5), " ")
	if query == "" {
		query = question
	}
	results, err := tavily(query, apiKey, ctx.MaxPerSource)
	if err != nil {
		return nil, err
	}
	out := []*records.Evidence{}
	for _, result := range results {
		if len(out) >= ctx.MaxPerSource {
			break
		}
		page, err := HTTPGet(result.URL, RequestOptions{UserAgent: BrowserUA})
		if err != nil {
			continue
		}
		text := StripHTML(string(page))
		if !IsRelevant(result.Title+" "+text, anchor) {
			continue
		}
		source := records.NewSource(result.URL, result.Title, "web")
		topic := "general"
		if len(anchor) > 0 {
			topic = anchor[0]
		}
		for _, sentence := range TopSentences(text, anchor, 1) {
			out = append(out, MakeEvidence(source, sentence, sentence, topic))
		}
	}
	return out, nil
}

func tavily(query, apiKey string, maxResults int) ([]tavilyResult, error) {
	payload, err := json.Marshal(map[string]any{
		"api_key": apiKey, "query": query, "max_results": maxResults,
	})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequest(http.MethodPost, tavilyURL, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		return nil, &HTTPError{URL: tavilyURL, StatusCode: resp.StatusCode}
	}
	var data struct {
		Results []struct {
			URL   string `json:"url"`
			Title string `json:"title"`
		} `json:"results"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&data); err != nil {
		return nil, err
	}
	out := make([]tavilyResult, 0, len(data.Results))
	for _, result := range data.Results {
		title := result.Title
		if title == "" {
			title = result.URL
		}
		out = append(out, tavilyResult{URL: result.URL, Title: title})
	}
	return out, nil
}

var (
	htmlBlockTags = []string{"script", "style", "nav", "header", "footer"}
	htmlTagRE     = regexp.MustCompile(`(?s)<[^>]+>`)
)

// StripHTML removes markup and collapses whitespace.
func StripHTML(page string) string {
	for _, tag := range htmlBlockTags {
		block := regexp.MustCompile(`(?is)<` + tag + `[^>]*>.*?</` + tag + `>`)
		page = block.ReplaceAllString(page, " ")
	}
	page = htmlTagRE.ReplaceAllString(page, " ")
	return strings.Join(strings.Fields(html.UnescapeString(page)), " ")
}
