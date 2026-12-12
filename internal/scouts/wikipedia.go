package scouts

import (
	"net/url"
	"strings"

	"github.com/Noriegoh/trawl/internal/records"
)

// Endpoints are variables so tests can point them at a local server.
var (
	wikipediaSearch  = "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=3&srsearch="
	wikipediaSummary = "https://en.wikipedia.org/api/rest_v1/page/summary/"
)

// WikipediaScout searches article titles and extracts relevant paragraphs.
func WikipediaScout(question string, ctx *Context) ([]*records.Evidence, error) {
	terms := Keywords(question)
	searchTerms := terms
	if len(searchTerms) > 4 {
		searchTerms = searchTerms[:4]
	}
	query := strings.Join(searchTerms, " ")
	if query == "" {
		query = question
	}
	search, err := JSONGet(wikipediaSearch + url.QueryEscape(query))
	if err != nil {
		return nil, err
	}
	scoring := ctx.Anchor
	if len(scoring) == 0 {
		scoring = terms
	}
	out := []*records.Evidence{}
	for _, rawHit := range nestedList(search, "query", "search") {
		if len(out) >= ctx.MaxPerSource {
			break
		}
		hit, ok := rawHit.(map[string]any)
		if !ok {
			continue
		}
		title, _ := hit["title"].(string)
		page, err := JSONGet(wikipediaSummary + url.QueryEscape(strings.ReplaceAll(title, " ", "_")))
		if err != nil {
			continue // one unavailable article must not kill the scout
		}
		extract, _ := page["extract"].(string)
		pageURL := nestedString(page, "content_urls", "desktop", "page")
		// A single shared term ("hydraulic") can match cylinders, mining, or
		// fracking; require real overlap with the research topic.
		if extract == "" || pageURL == "" || !IsRelevant(title+" "+extract, scoring) {
			continue
		}
		source := records.NewSource(pageURL, title, "wikipedia")
		topic := "general"
		if len(scoring) > 0 {
			topic = scoring[0]
		}
		for _, sentence := range TopSentences(extract, scoring, 1) {
			out = append(out, MakeEvidence(source, sentence, sentence, topic))
		}
	}
	return out, nil
}

func nestedList(data map[string]any, keys ...string) []any {
	var current any = data
	for _, key := range keys {
		object, ok := current.(map[string]any)
		if !ok {
			return nil
		}
		current = object[key]
	}
	list, _ := current.([]any)
	return list
}

func nestedString(data map[string]any, keys ...string) string {
	var current any = data
	for _, key := range keys {
		object, ok := current.(map[string]any)
		if !ok {
			return ""
		}
		current = object[key]
	}
	text, _ := current.(string)
	return text
}
