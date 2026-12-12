package scouts

import (
	"fmt"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/Noriegoh/trawl/internal/records"
)

// semanticScholarAPI is a variable so tests can point it at a local server.
var semanticScholarAPI = "https://api.semanticscholar.org/graph/v1/paper/search" +
	"?fields=title,abstract,url,authors,year,venue,openAccessPdf&limit=%d&query=%s"

var (
	ssJSONGet         = JSONGet
	ssRequestInterval = time.Second
	ssLock            sync.Mutex
	ssLastRequest     time.Time
	ssHasRequested    bool
	ssNow             = time.Now
	ssSleep           = time.Sleep
)

// SemanticScholarScout searches the Graph API for papers and abstracts.
func SemanticScholarScout(question string, ctx *Context) ([]*records.Evidence, error) {
	terms := Keywords(question)
	// The Graph API ranks by relevance, so pass the topic anchor plus the
	// question's own terms. No hand-tuned modifier list: the same code must
	// work for any instruction.
	queryTerms := dedupe(append(append([]string{}, ctx.Anchor...), terms...))
	if len(queryTerms) > 8 {
		queryTerms = queryTerms[:8]
	}
	query := strings.Join(queryTerms, " ")
	if query == "" {
		query = question
	}
	rawURL := fmt.Sprintf(
		semanticScholarAPI, ctx.MaxPerSource*4, url.QueryEscape(query),
	)
	data, err := rateLimitedJSONGet(rawURL)
	if err != nil {
		return nil, err
	}
	scoring := ctx.Anchor
	if len(scoring) == 0 {
		scoring = terms
	}
	out := []*records.Evidence{}
	papers, _ := data["data"].([]any)
	for _, rawPaper := range papers {
		paper, ok := rawPaper.(map[string]any)
		if !ok {
			continue
		}
		abstract, _ := paper["abstract"].(string)
		link, _ := paper["url"].(string)
		if abstract == "" || link == "" {
			continue
		}
		title, _ := paper["title"].(string)
		if !IsRelevant(title+" "+abstract, scoring) {
			continue
		}
		year := scalarString(paper["year"])
		if minYear := ctx.MinYear(); minYear > 0 && isDigits(year) && atoi(year) < minYear {
			continue
		}
		authors := []string{}
		if rawAuthors, ok := paper["authors"].([]any); ok {
			for _, rawAuthor := range rawAuthors {
				if author, ok := rawAuthor.(map[string]any); ok {
					name, _ := author["name"].(string)
					authors = append(authors, name)
				}
			}
		}
		pdfURL := ""
		if openAccess, ok := paper["openAccessPdf"].(map[string]any); ok {
			pdfURL, _ = openAccess["url"].(string)
		}
		source := records.Source{
			URL:     link,
			Title:   title,
			Kind:    "semantic_scholar",
			Authors: authors,
			Year:    year,
			Snippet: abstract,
			PDFURL:  pdfURL,
		}
		if len(out) >= ctx.MaxPerSource {
			break
		}
		topic := "general"
		if len(scoring) > 0 {
			topic = scoring[0]
		}
		for _, sentence := range TopSentences(abstract, scoring, 1) {
			out = append(out, MakeEvidence(source, sentence, sentence, topic))
		}
	}
	return out, nil
}

func rateLimitedJSONGet(rawURL string) (map[string]any, error) {
	apiKey := strings.TrimSpace(os.Getenv("S2_API_KEY"))
	var headers map[string]string
	if apiKey != "" {
		headers = map[string]string{"x-api-key": apiKey}
	}
	ssLock.Lock()
	defer ssLock.Unlock()
	if ssHasRequested {
		if wait := ssRequestInterval - ssNow().Sub(ssLastRequest); wait > 0 {
			ssSleep(wait)
		}
	}
	ssLastRequest = ssNow()
	ssHasRequested = true
	// Unauthenticated Graph API access is strictly rate limited; back off
	// longer than the default before retrying a 429.
	return ssJSONGet(rawURL, RequestOptions{
		Headers: headers, BackoffBase: 5 * time.Second,
	})
}

func dedupe(values []string) []string {
	seen := map[string]struct{}{}
	out := make([]string, 0, len(values))
	for _, value := range values {
		if _, exists := seen[value]; exists {
			continue
		}
		seen[value] = struct{}{}
		out = append(out, value)
	}
	return out
}

func scalarString(value any) string {
	switch typed := value.(type) {
	case string:
		return typed
	case float64:
		return strconv.Itoa(int(typed))
	case int:
		return strconv.Itoa(typed)
	}
	return ""
}
