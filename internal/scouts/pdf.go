// PDF extraction shared by local-file scouts and paper-corpus hydration.
package scouts

import (
	"bytes"
	"crypto/sha1"
	"encoding/hex"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/ledongthuc/pdf"

	"github.com/Noriegoh/trawl/internal/records"
)

// DefaultMaxChars caps extracted text per paper.
const DefaultMaxChars = 120_000

// PDFScoutFile extracts evidence from a local PDF.
func PDFScoutFile(path, question string, ctx *Context) ([]*records.Evidence, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	absolute, err := filepath.Abs(path)
	if err != nil {
		absolute = path
	}
	document, err := ReadDocument(
		data, records.NewSource(FileURL(absolute), filepath.Base(path), "pdf"), "", DefaultMaxChars,
	)
	if err != nil {
		return nil, err
	}
	return DocumentEvidence(document, scoringTerms(question, ctx), ctx.MaxPerSource), nil
}

// PDFScoutURL extracts evidence from a remote PDF.
func PDFScoutURL(rawURL, question string, ctx *Context) ([]*records.Evidence, error) {
	data, err := HTTPGet(rawURL, RequestOptions{Timeout: 60 * time.Second})
	if err != nil {
		return nil, err
	}
	document, err := ReadDocument(
		data, records.NewSource(rawURL, lastPathSegment(rawURL), "pdf"), "", DefaultMaxChars,
	)
	if err != nil {
		return nil, err
	}
	return DocumentEvidence(document, scoringTerms(question, ctx), ctx.MaxPerSource), nil
}

// ReadDocument extracts page-marked text, truncating explicitly at maxChars
// runes.
func ReadDocument(
	data []byte,
	source records.Source,
	abstract string,
	maxChars int,
) (records.PaperDocument, error) {
	if maxChars <= 0 {
		maxChars = DefaultMaxChars
	}
	rawPages, warnings, err := PDFPages(data)
	if err != nil {
		return records.PaperDocument{}, err
	}
	pages := make([]string, 0, len(rawPages))
	remaining := maxChars
	truncated := false
	hasText := false
	for _, page := range rawPages {
		if remaining <= 0 {
			truncated = true
			break
		}
		runes := []rune(page)
		if len(runes) > remaining {
			pages = append(pages, string(runes[:remaining]))
			truncated = true
			break
		}
		pages = append(pages, page)
		remaining -= len(runes)
		if strings.TrimSpace(page) != "" {
			hasText = true
		}
	}
	marked := make([]string, 0, len(pages))
	for index, page := range pages {
		marked = append(marked, fmt.Sprintf("[page %d]\n%s", index+1, strings.TrimSpace(page)))
	}
	if warnings == nil {
		warnings = []string{}
	}
	status := "abstract_only"
	switch {
	case truncated:
		status = "truncated"
	case hasText:
		status = "full_text"
	}
	return records.PaperDocument{
		ID:             "P" + shortHash(source.URL),
		Source:         source,
		Abstract:       abstract,
		FullText:       strings.Join(marked, "\n\f\n"),
		PageCount:      len(rawPages),
		TextStatus:     status,
		ParserWarnings: warnings,
	}, nil
}

// PDFPages extracts text page by page. Structural problems are errors;
// per-page extraction failures become warnings so one bad page does not
// discard the rest of the paper.
func PDFPages(data []byte) (pages []string, warnings []string, err error) {
	if err := validatePDF(data); err != nil {
		return nil, nil, err
	}
	reader, err := pdf.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, nil, fmt.Errorf("could not parse PDF: %w", err)
	}
	pages = make([]string, 0, reader.NumPage())
	warnings = []string{}
	for number := 1; number <= reader.NumPage(); number++ {
		page := reader.Page(number)
		if page.V.IsNull() {
			pages = append(pages, "")
			continue
		}
		text, extractErr := page.GetPlainText(nil)
		if extractErr != nil {
			warnings = append(warnings, fmt.Sprintf("page %d: %v", number, extractErr))
			pages = append(pages, "")
			continue
		}
		pages = append(pages, text)
	}
	return pages, warnings, nil
}

func validatePDF(data []byte) error {
	head := data
	if len(head) > 1024 {
		head = head[:1024]
	}
	if !bytes.Contains(head, pdfMagic) {
		return errors.New("downloaded content is not a PDF (missing PDF header)")
	}
	tail := data
	if len(tail) > 4096 {
		tail = tail[len(tail)-4096:]
	}
	if !bytes.Contains(tail, []byte("%%EOF")) {
		return errors.New("PDF appears truncated (missing EOF marker)")
	}
	return nil
}

var pageMarker = regexp.MustCompile(`^\[page \d+\]\s*`)

// DocumentEvidence selects the most relevant sentence from each page.
func DocumentEvidence(
	document records.PaperDocument,
	terms []string,
	limit int,
) []*records.Evidence {
	type candidate struct {
		relevance int
		page      int
		sentence  string
	}
	var candidates []candidate
	for pageNumber, page := range document.Pages() {
		pageText := pageMarker.ReplaceAllString(page, "")
		for _, sentence := range Sentences(pageText) {
			if relevance := Relevance(sentence, terms); relevance > 0 {
				candidates = append(candidates, candidate{relevance, pageNumber + 1, sentence})
			}
		}
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		if candidates[i].relevance != candidates[j].relevance {
			return candidates[i].relevance > candidates[j].relevance
		}
		if candidates[i].page != candidates[j].page {
			return candidates[i].page < candidates[j].page
		}
		return len(candidates[i].sentence) < len(candidates[j].sentence)
	})
	credibility := 0.9
	if document.Source.Kind == "pdf" {
		credibility = 0.8
	}
	topic := "general"
	if len(terms) > 0 {
		topic = terms[0]
	}
	selected := []*records.Evidence{}
	seenPages := map[int]bool{}
	for _, item := range candidates {
		if seenPages[item.page] {
			continue
		}
		seenPages[item.page] = true
		page := item.page
		selected = append(selected, &records.Evidence{
			Claim:       item.sentence,
			Quote:       item.sentence,
			Source:      document.Source,
			Credibility: credibility,
			Topic:       topic,
			Page:        &page,
			RetrievedAt: records.NowISO(),
		})
		if len(selected) >= limit {
			break
		}
	}
	return selected
}

func scoringTerms(question string, ctx *Context) []string {
	if len(ctx.Anchor) > 0 {
		return ctx.Anchor
	}
	return Keywords(question)
}

// FileURL converts a local path to a file:// URL.
func FileURL(absolutePath string) string {
	return (&url.URL{
		Scheme: "file",
		Path:   "/" + strings.TrimPrefix(filepath.ToSlash(absolutePath), "/"),
	}).String()
}

func lastPathSegment(rawURL string) string {
	trimmed := strings.TrimRight(rawURL, "/")
	if index := strings.LastIndex(trimmed, "/"); index >= 0 {
		return trimmed[index+1:]
	}
	return rawURL
}

func shortHash(text string) string {
	sum := sha1.Sum([]byte(text))
	return hex.EncodeToString(sum[:])[:10]
}
