// Package records defines the core data records shared across the pipeline.
package records

import (
	"crypto/sha1"
	"encoding/hex"
	"strings"
	"time"
)

// NowISO returns the current UTC time in RFC 3339 second precision.
func NowISO() string {
	return time.Now().UTC().Format("2006-01-02T15:04:05Z")
}

// Source is where evidence came from.
type Source struct {
	URL     string   `json:"url"`
	Title   string   `json:"title"`
	Kind    string   `json:"kind"` // arxiv | wikipedia | web | semantic_scholar | github | pdf
	Authors []string `json:"authors"`
	Year    string   `json:"year"`
	Snippet string   `json:"snippet"`
	PDFURL  string   `json:"pdf_url"`
}

// NewSource builds a Source with non-nil slice fields so JSON matches the
// documented schema ([] rather than null).
func NewSource(url, title, kind string) Source {
	return Source{URL: url, Title: title, Kind: kind, Authors: []string{}}
}

// Evidence is a single grounded claim: the writer may only use these.
type Evidence struct {
	ID          string  `json:"id"`
	Claim       string  `json:"claim"`
	Quote       string  `json:"quote"`
	Source      Source  `json:"source"`
	RetrievedAt string  `json:"retrieved_at"`
	Credibility float64 `json:"credibility"` // 0..1, set by the scout heuristic
	Topic       string  `json:"topic"`
	Page        *int    `json:"page"`
}

// MakeID derives a stable evidence ID from a source URL and quote.
func MakeID(url, quote string) string {
	sum := sha1.Sum([]byte(url + "\n" + quote))
	return "E" + hex.EncodeToString(sum[:])[:10]
}

// PaperDocument is a paper's available full text, kept separate from
// extracted evidence.
type PaperDocument struct {
	ID             string   `json:"id"`
	Source         Source   `json:"source"`
	Abstract       string   `json:"abstract"`
	FullText       string   `json:"full_text"`
	PageCount      int      `json:"page_count"`
	TextStatus     string   `json:"text_status"` // full_text | truncated | abstract_only
	ParserWarnings []string `json:"parser_warnings"`
}

// Pages splits the page-marked full text back into pages.
func (p PaperDocument) Pages() []string {
	parts := strings.Split(p.FullText, "\n\f\n")
	pages := make([]string, 0, len(parts))
	for _, part := range parts {
		if strings.TrimSpace(part) != "" {
			pages = append(pages, part)
		}
	}
	return pages
}

// SubQuestion is one scoped question in a research plan.
type SubQuestion struct {
	ID        string `json:"id"`
	Question  string `json:"question"`
	Rationale string `json:"rationale"`
}

// ResearchPlan is the instruction split into scoped questions.
type ResearchPlan struct {
	Instruction     string        `json:"instruction"`
	SubQuestions    []SubQuestion `json:"sub_questions"`
	SuccessCriteria []string      `json:"success_criteria"`
}

// Decision is an implementation decision proposed from the evidence.
type Decision struct {
	Topic        string   `json:"topic"`
	Decision     string   `json:"decision"`
	Alternatives []string `json:"alternatives"`
	Rationale    string   `json:"rationale"`
	EvidenceIDs  []string `json:"evidence_ids"`
	ID           string   `json:"id"`
}

// HandoffItem is a decision packaged for a human or an executing agent.
type HandoffItem struct {
	ID           string   `json:"id"`
	Topic        string   `json:"topic"`
	Action       string   `json:"action"`
	Alternatives []string `json:"alternatives"`
	Rationale    string   `json:"rationale"`
	Evidence     []string `json:"evidence"` // evidence IDs
	Sources      []string `json:"sources"`  // URLs backing the evidence
	Status       string   `json:"status"`   // proposed | approved | rejected | implemented
	Note         string   `json:"note"`
}
