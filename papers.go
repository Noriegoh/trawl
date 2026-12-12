// Discover, hydrate, and persist the full-text paper corpus for analysis.
package trawl

import (
	"crypto/sha1"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/Noriegoh/trawl/internal/evidence"
	"github.com/Noriegoh/trawl/internal/records"
	"github.com/Noriegoh/trawl/internal/scouts"
)

// Corpus limits: bound model input while marking truncation explicitly.
const (
	MaxCharsPerPaper = 120_000
	PassagesPerPaper = 5
)

// CollectPapers fetches full text for unique discovered papers and extracts
// page evidence. Locally supplied PDFs are prioritized. A missing PDF keeps an
// explicit abstract-only record rather than being presented as a full paper.
func CollectPapers(
	store *evidence.Store,
	localPDFPaths []string,
	instruction string,
	limit int,
	existing []records.PaperDocument,
) ([]records.PaperDocument, []string) {
	documents := append([]records.PaperDocument{}, existing...)
	knownURLs := map[string]bool{}
	for _, paper := range documents {
		knownURLs[paper.Source.URL] = true
	}
	errors := []string{}
	terms := scouts.Keywords(instruction)

	for _, path := range localPDFPaths {
		if len(documents) >= limit {
			errors = append(errors, fmt.Sprintf("paper limit %d reached; skipped local PDF %s", limit, path))
			continue
		}
		absolute, err := filepath.Abs(path)
		if err != nil {
			absolute = path
		}
		rawURL := scouts.FileURL(absolute)
		if knownURLs[rawURL] {
			continue
		}
		data, err := os.ReadFile(path)
		if err != nil {
			errors = append(errors, fmt.Sprintf("full text %s: %v", path, err))
			continue
		}
		source := records.NewSource(rawURL, filepath.Base(path), "pdf")
		paper, err := scouts.ReadDocument(data, source, "", MaxCharsPerPaper)
		if err != nil {
			errors = append(errors, fmt.Sprintf("full text %s: %v", path, err))
			continue
		}
		recordParserWarnings(paper, &errors)
		if paper.TextStatus == "abstract_only" {
			errors = append(errors, fmt.Sprintf("full text %s: no extractable PDF text", path))
		}
		addPaper(paper, &documents, knownURLs, store, terms)
	}

	for _, source := range discoveredSources(store) {
		if len(documents) >= limit {
			break
		}
		if knownURLs[source.URL] {
			continue
		}
		paper := abstractOnly(source)
		if source.PDFURL != "" {
			data, err := scouts.FetchPDF(source.PDFURL, 60*time.Second)
			if err != nil {
				errors = append(errors, fmt.Sprintf("full text %s: %v", source.Title, err))
			} else if parsed, err := scouts.ReadDocument(data, source, source.Snippet, MaxCharsPerPaper); err != nil {
				errors = append(errors, fmt.Sprintf("full text %s: %v", source.Title, err))
			} else {
				paper = parsed
				recordParserWarnings(paper, &errors)
				if paper.TextStatus == "abstract_only" {
					errors = append(errors, fmt.Sprintf("full text %s: downloaded PDF had no extractable text", source.Title))
				}
			}
		} else {
			errors = append(errors, fmt.Sprintf("full text %s: no open-access PDF URL; using abstract only", source.Title))
		}
		addPaper(paper, &documents, knownURLs, store, terms)
	}
	return documents, errors
}

type corpusSource struct {
	URL     string   `json:"url"`
	PDFURL  string   `json:"pdf_url"`
	Title   string   `json:"title"`
	Kind    string   `json:"kind"`
	Authors []string `json:"authors"`
	Year    string   `json:"year"`
}

type corpusEntry struct {
	ID             string       `json:"id"`
	Source         corpusSource `json:"source"`
	Abstract       string       `json:"abstract"`
	FullText       string       `json:"full_text"`
	PageCount      int          `json:"page_count"`
	TextStatus     string       `json:"text_status"`
	ParserWarnings []string     `json:"parser_warnings"`
}

// SaveCorpus writes papers.json and papers.md.
func SaveCorpus(directory string, papers []records.PaperDocument) error {
	if err := os.MkdirAll(directory, 0o755); err != nil {
		return err
	}
	entries := make([]corpusEntry, 0, len(papers))
	for _, paper := range papers {
		authors := paper.Source.Authors
		if authors == nil {
			authors = []string{}
		}
		warnings := paper.ParserWarnings
		if warnings == nil {
			warnings = []string{}
		}
		entries = append(entries, corpusEntry{
			ID: paper.ID,
			Source: corpusSource{
				URL:     paper.Source.URL,
				PDFURL:  paper.Source.PDFURL,
				Title:   paper.Source.Title,
				Kind:    paper.Source.Kind,
				Authors: authors,
				Year:    paper.Source.Year,
			},
			Abstract:       paper.Abstract,
			FullText:       paper.FullText,
			PageCount:      paper.PageCount,
			TextStatus:     paper.TextStatus,
			ParserWarnings: warnings,
		})
	}
	asJSON, err := json.MarshalIndent(entries, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(directory, "papers.json"), asJSON, 0o644); err != nil {
		return err
	}
	return os.WriteFile(
		filepath.Join(directory, "papers.md"),
		[]byte(CorpusToMarkdown(papers)),
		0o644,
	)
}

// CorpusToMarkdown renders the corpus manifest.
func CorpusToMarkdown(papers []records.PaperDocument) string {
	lines := []string{"# Paper corpus", ""}
	if len(papers) == 0 {
		return strings.Join(append(lines, "_No papers were available to analyze._", ""), "\n")
	}
	for _, paper := range papers {
		authors := strings.Join(paper.Source.Authors, ", ")
		if authors == "" {
			authors = "unknown"
		}
		year := paper.Source.Year
		if year == "" {
			year = "unknown"
		}
		lines = append(lines,
			fmt.Sprintf("## %s: %s", paper.ID, paper.Source.Title),
			"",
			"- **Text available:** "+paper.TextStatus,
			fmt.Sprintf("- **Pages:** %d", paper.PageCount),
			"- **Authors:** "+authors,
			"- **Year:** "+year,
			"- **Source:** "+paper.Source.URL,
		)
		if len(paper.ParserWarnings) > 0 {
			lines = append(lines, fmt.Sprintf(
				"- **PDF parser warnings:** %d (first: %s)",
				len(paper.ParserWarnings), paper.ParserWarnings[0],
			))
		}
		if paper.Abstract != "" {
			lines = append(lines, "", "**Abstract:** "+paper.Abstract)
		}
		lines = append(lines, "")
	}
	return strings.Join(lines, "\n")
}

// discoveredSources returns unique papers, best first: open-access PDFs,
// then arXiv, then credibility.
func discoveredSources(store *evidence.Store) []records.Source {
	type ranked struct {
		priority float64
		source   records.Source
	}
	sources := map[string]ranked{}
	for _, item := range store.Items() {
		source := item.Source
		if source.Kind != "arxiv" && source.Kind != "semantic_scholar" {
			continue
		}
		priority := item.Credibility
		if source.PDFURL != "" {
			priority += 2
		}
		if source.Kind == "arxiv" {
			priority++
		}
		current, exists := sources[source.URL]
		if !exists || priority > current.priority {
			sources[source.URL] = ranked{priority, source}
		}
	}
	list := make([]ranked, 0, len(sources))
	for _, entry := range sources {
		list = append(list, entry)
	}
	sort.SliceStable(list, func(i, j int) bool { return list[i].priority > list[j].priority })
	out := make([]records.Source, len(list))
	for index, entry := range list {
		out[index] = entry.source
	}
	return out
}

func abstractOnly(source records.Source) records.PaperDocument {
	return records.PaperDocument{
		ID:             "P" + paperHash(source.URL),
		Source:         source,
		Abstract:       source.Snippet,
		TextStatus:     "abstract_only",
		ParserWarnings: []string{},
	}
}

func addPaper(
	paper records.PaperDocument,
	documents *[]records.PaperDocument,
	knownURLs map[string]bool,
	store *evidence.Store,
	terms []string,
) {
	*documents = append(*documents, paper)
	knownURLs[paper.Source.URL] = true
	for _, item := range scouts.DocumentEvidence(paper, terms, PassagesPerPaper) {
		store.Add(item)
	}
}

func recordParserWarnings(paper records.PaperDocument, errors *[]string) {
	if len(paper.ParserWarnings) == 0 {
		return
	}
	*errors = append(*errors, fmt.Sprintf(
		"full text %s: PDF parsed with %d warning(s): %s",
		paper.Source.Title, len(paper.ParserWarnings), paper.ParserWarnings[0],
	))
}

func paperHash(text string) string {
	sum := sha1.Sum([]byte(text))
	return hex.EncodeToString(sum[:])[:10]
}
