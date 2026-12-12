package scouts

import (
	"encoding/xml"
	"fmt"
	"net/url"
	"strconv"
	"strings"

	"github.com/Noriegoh/trawl/internal/records"
)

// arxivAPI is a variable so tests can point it at a local server.
var arxivAPI = "http://export.arxiv.org/api/query"

type atomFeed struct {
	Entries []atomEntry `xml:"entry"`
}

type atomEntry struct {
	Title     string `xml:"title"`
	Summary   string `xml:"summary"`
	ID        string `xml:"id"`
	Published string `xml:"published"`
	Authors   []struct {
		Name string `xml:"name"`
	} `xml:"author"`
}

// ArxivScout searches arXiv and extracts abstract evidence.
func ArxivScout(question string, ctx *Context) ([]*records.Evidence, error) {
	terms := Keywords(question)
	anchor := ctx.Anchor
	if len(anchor) == 0 {
		anchor = terms
	}
	// Search the core topic terms rather than a modifier phrase: requiring
	// "advanced GPU-based" alongside "hydraulic" finds nothing.
	modifiers := map[string]bool{"advanced": true, "gpu-based": true, "simulation": true, "simulations": true}
	gate := filterTerms(anchor, modifiers)
	if len(gate) == 0 {
		gate = anchor
	}
	queryTerms := gate
	if len(queryTerms) > 2 {
		queryTerms = queryTerms[:2]
	}
	if len(queryTerms) == 0 && len(terms) > 0 {
		queryTerms = terms
		if len(queryTerms) > 2 {
			queryTerms = queryTerms[:2]
		}
	}
	parts := make([]string, 0, len(queryTerms))
	for _, term := range queryTerms {
		parts = append(parts, "all:"+term)
	}
	queryText := strings.Join(parts, " AND ")
	if queryText == "" {
		queryText = question
	}
	limit := ctx.MaxPerSource * 8
	if limit < 24 {
		limit = 24
	}
	rawURL := fmt.Sprintf(
		"%s?search_query=%s&start=0&max_results=%d&sortBy=relevance",
		arxivAPI, url.QueryEscape(queryText), limit,
	)
	data, err := HTTPGet(rawURL)
	if err != nil {
		return nil, err
	}
	var feed atomFeed
	if err := xml.Unmarshal(data, &feed); err != nil {
		return nil, fmt.Errorf("invalid arXiv response: %w", err)
	}

	scoring := ctx.Anchor
	if len(scoring) == 0 {
		scoring = terms
	}
	out := []*records.Evidence{}
	for _, entry := range feed.Entries {
		title := collapse(entry.Title)
		summary := collapse(entry.Summary)
		if !IsRelevant(title+" "+summary, gate) {
			continue
		}
		year := ""
		if len(entry.Published) >= 4 {
			year = entry.Published[:4]
		}
		if minYear := ctx.MinYear(); minYear > 0 && isDigits(year) && atoi(year) < minYear {
			continue
		}
		arxivID := entry.ID
		if index := strings.LastIndex(arxivID, "/"); index >= 0 {
			arxivID = arxivID[index+1:]
		}
		source := records.Source{
			URL:     entry.ID,
			Title:   title,
			Kind:    "arxiv",
			Authors: []string{},
			Year:    year,
			Snippet: summary,
			PDFURL:  "https://arxiv.org/pdf/" + arxivID,
		}
		for _, author := range entry.Authors {
			source.Authors = append(source.Authors, author.Name)
		}
		if len(out) >= ctx.MaxPerSource {
			break
		}
		topic := "general"
		if len(scoring) > 0 {
			topic = scoring[0]
		}
		for _, sentence := range TopSentences(summary, scoring, 1) {
			out = append(out, MakeEvidence(source, sentence, sentence, topic))
		}
	}
	return out, nil
}

func collapse(text string) string { return strings.Join(strings.Fields(text), " ") }

func filterTerms(terms []string, excluded map[string]bool) []string {
	out := make([]string, 0, len(terms))
	for _, term := range terms {
		if !excluded[term] {
			out = append(out, term)
		}
	}
	return out
}

func isDigits(text string) bool {
	if text == "" {
		return false
	}
	for _, r := range text {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func atoi(text string) int {
	value, _ := strconv.Atoi(text)
	return value
}
