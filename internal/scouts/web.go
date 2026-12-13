// Web search works without a key through DuckDuckGo's HTML endpoint.
// TAVILY_API_KEY is optional and gives higher-quality, less throttled results.
package scouts

import (
	"bytes"
	"encoding/json"
	"errors"
	"html"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strings"
	"time"

	"github.com/Noriegoh/trawl/internal/records"
)

// These are variables so tests can point them at a local server.
var (
	tavilyURL     = "https://api.tavily.com/search"
	duckDuckGoURL = "https://html.duckduckgo.com/html/"
)

type webResult struct {
	URL   string
	Title string
}

// WebScout searches the web (Tavily when keyed, DuckDuckGo otherwise) and
// extracts relevant page sentences.
func WebScout(question string, ctx *Context) ([]*records.Evidence, error) {
	terms := Keywords(question)
	anchor := ctx.Anchor
	if len(anchor) == 0 {
		anchor = terms
	}
	query := strings.Join(firstN(anchor, 5), " ")
	if query == "" {
		query = question
	}
	var results []webResult
	var err error
	if apiKey := strings.TrimSpace(os.Getenv("TAVILY_API_KEY")); apiKey != "" {
		results, err = tavily(query, apiKey, ctx.MaxPerSource)
	} else {
		results, err = duckDuckGo(query, ctx.MaxPerSource)
	}
	if err != nil {
		return nil, err
	}
	out := []*records.Evidence{}
	for _, result := range results {
		if len(out) >= ctx.MaxPerSource {
			break
		}
		text := pageText(result.URL)
		if text == "" || !IsRelevant(result.Title+" "+text, anchor) {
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

// minHTTPTextChars: below this, a page is probably a JS shell or a block page.
const minHTTPTextChars = 200

// pageText fetches a page over HTTP and falls back to the optional
// agent-browser CLI when the response fails or carries too little text.
func pageText(rawURL string) string {
	text := ""
	if page, err := HTTPGet(rawURL, RequestOptions{UserAgent: BrowserUA}); err == nil {
		text = StripHTML(string(page))
	}
	if len(text) >= minHTTPTextChars {
		return text
	}
	if browserText, ok := agentBrowserRead(rawURL); ok {
		return browserText
	}
	return text
}

func tavily(query, apiKey string, maxResults int) ([]webResult, error) {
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
	out := make([]webResult, 0, len(data.Results))
	for _, result := range data.Results {
		title := result.Title
		if title == "" {
			title = result.URL
		}
		out = append(out, webResult{URL: result.URL, Title: title})
	}
	return out, nil
}

var duckResultRE = regexp.MustCompile(
	`(?s)<a[^>]*class="[^"]*\bresult__a\b[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>`,
)

// duckDuckGo performs keyless web search via DuckDuckGo's HTML endpoint.
func duckDuckGo(query string, maxResults int) ([]webResult, error) {
	target := duckDuckGoURL + "?q=" + url.QueryEscape(query)
	page, err := HTTPGet(target, RequestOptions{UserAgent: BrowserUA})
	if err != nil {
		return nil, err
	}
	out := []webResult{}
	seen := map[string]bool{}
	for _, match := range duckResultRE.FindAllStringSubmatch(string(page), -1) {
		link := duckLink(html.UnescapeString(match[1]))
		if link == "" || seen[link] {
			continue
		}
		seen[link] = true
		title := strings.TrimSpace(StripHTML(match[2]))
		if title == "" {
			title = link
		}
		out = append(out, webResult{URL: link, Title: title})
		if len(out) >= maxResults {
			break
		}
	}
	if len(out) == 0 {
		return nil, errors.New(
			"web search returned no results; DuckDuckGo may be rate limiting " +
				"(set TAVILY_API_KEY for a keyed search)",
		)
	}
	return out, nil
}

// duckLink unwraps DuckDuckGo redirect links and rejects non-HTTP targets.
func duckLink(href string) string {
	if strings.HasPrefix(href, "//") {
		href = "https:" + href
	}
	parsed, err := url.Parse(href)
	if err != nil {
		return ""
	}
	if strings.Contains(parsed.Host, "duckduckgo.com") {
		return parsed.Query().Get("uddg")
	}
	if parsed.Scheme != "http" && parsed.Scheme != "https" {
		return ""
	}
	return href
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
