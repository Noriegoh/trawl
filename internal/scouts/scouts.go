// Package scouts contains the source scouts (arXiv, Wikipedia, Semantic
// Scholar, GitHub, web, PDF) and their shared fetching and relevance helpers.
package scouts

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/Noriegoh/trawl/internal/evidence"
	"github.com/Noriegoh/trawl/internal/records"
)

// UserAgent identifies trawl to APIs and publishers.
const UserAgent = "trawl/0.1 (research agent; +https://github.com)"

// BrowserUA is used when a publisher rejects non-browser agents.
const BrowserUA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 " +
	"(KHTML, like Gecko) Chrome/120 Safari/537.36"

var pdfMagic = []byte("%PDF-")

// Context carries per-run scout settings.
type Context struct {
	MaxPerSource int
	Anchor       []string
	RecencyYears int
	Errors       []string
}

// MinYear is the oldest publication year allowed by recency settings (0 = any).
func (c *Context) MinYear() int {
	if c.RecencyYears == 0 {
		return 0
	}
	return time.Now().Year() - c.RecencyYears
}

// RequestOptions configures one HTTP request; zero values use defaults.
type RequestOptions struct {
	Timeout     time.Duration
	UserAgent   string
	Headers     map[string]string
	BackoffBase time.Duration // base for exponential backoff (default 2s)
}

// HTTPError preserves the status code for callers that handle specific
// responses (for example publisher 403s).
type HTTPError struct {
	URL        string
	StatusCode int
	Status     string
	Err        error
}

func (e *HTTPError) Error() string {
	return fmt.Sprintf("%s: HTTP %d %s", e.URL, e.StatusCode, http.StatusText(e.StatusCode))
}

// Unwrap exposes the underlying transport error, if any.
func (e *HTTPError) Unwrap() error { return e.Err }

// HTTPGet performs a GET with retry/backoff for rate limits (429) and
// transient 5xx responses.
func HTTPGet(rawURL string, options ...RequestOptions) ([]byte, error) {
	opts := RequestOptions{}
	if len(options) > 0 {
		opts = options[0]
	}
	if opts.Timeout == 0 {
		opts.Timeout = 20 * time.Second
	}
	if opts.UserAgent == "" {
		opts.UserAgent = UserAgent
	}
	if opts.BackoffBase == 0 {
		opts.BackoffBase = 2 * time.Second
	}
	client := &http.Client{Timeout: opts.Timeout}
	var last error
	for attempt := 0; attempt < 3; attempt++ {
		req, err := http.NewRequest(http.MethodGet, rawURL, nil)
		if err != nil {
			return nil, err
		}
		req.Header.Set("User-Agent", opts.UserAgent)
		for key, value := range opts.Headers {
			req.Header.Set(key, value)
		}
		resp, err := client.Do(req)
		if err != nil {
			last = err
		} else {
			body, readErr := io.ReadAll(resp.Body)
			resp.Body.Close()
			if resp.StatusCode < 400 && readErr == nil {
				return body, nil
			}
			if readErr != nil {
				last = readErr
			} else {
				last = &HTTPError{URL: rawURL, StatusCode: resp.StatusCode, Err: readErr}
				if resp.StatusCode != http.StatusTooManyRequests && resp.StatusCode < 500 {
					return nil, last
				}
			}
		}
		delay := time.Duration(math.Pow(
			opts.BackoffBase.Seconds(), float64(attempt),
		) * float64(time.Second))
		time.Sleep(delay)
	}
	if last == nil {
		last = errors.New("request failed")
	}
	return nil, last
}

// JSONGet fetches and decodes a JSON object.
func JSONGet(rawURL string, options ...RequestOptions) (map[string]any, error) {
	data, err := HTTPGet(rawURL, options...)
	if err != nil {
		return nil, err
	}
	var value map[string]any
	if err := json.Unmarshal(data, &value); err != nil {
		return nil, fmt.Errorf("invalid JSON from %s: %w", rawURL, err)
	}
	return value, nil
}

// FetchPDF downloads a PDF, resolving HTML landing pages and publisher
// blocks: it tries the normal agent, then a browser agent, and follows a
// declared PDF link when the response is HTML.
func FetchPDF(rawURL string, timeout time.Duration) ([]byte, error) {
	if timeout == 0 {
		timeout = 60 * time.Second
	}
	attempts := []struct {
		ua      string
		headers map[string]string
	}{
		{UserAgent, nil},
		{BrowserUA, map[string]string{"Accept": "application/pdf,*/*"}},
	}
	var last error
	for _, attempt := range attempts {
		data, err := HTTPGet(rawURL, RequestOptions{
			Timeout: timeout, UserAgent: attempt.ua, Headers: attempt.headers,
		})
		if err != nil {
			last = err
			continue
		}
		if bytes.HasPrefix(data, pdfMagic) {
			return data, nil
		}
		resolved := pdfFromHTML(data, rawURL)
		if resolved != "" && resolved != rawURL {
			resolvedData, err := HTTPGet(resolved, RequestOptions{
				Timeout: timeout, UserAgent: BrowserUA,
			})
			if err != nil {
				last = err
				continue
			}
			if bytes.HasPrefix(resolvedData, pdfMagic) {
				return resolvedData, nil
			}
		}
		last = errors.New("downloaded content is not a PDF (missing PDF header)")
	}
	if last == nil {
		last = errors.New("could not download a PDF")
	}
	return nil, last
}

var (
	citationPDF = regexp.MustCompile(`(?i)<meta[^>]+name=["']citation_pdf_url["'][^>]+content=["']([^"']+)`)
	pdfHref     = regexp.MustCompile(`(?i)href=["']([^"']+\.pdf[^"']*)["']`)
)

func pdfFromHTML(data []byte, baseURL string) string {
	text := string(data)
	for _, pattern := range []*regexp.Regexp{citationPDF, pdfHref} {
		match := pattern.FindStringSubmatch(text)
		if len(match) < 2 {
			continue
		}
		base, err := url.Parse(baseURL)
		if err != nil {
			return match[1]
		}
		ref, err := url.Parse(match[1])
		if err != nil {
			return ""
		}
		return base.ResolveReference(ref).String()
	}
	return ""
}

// MakeEvidence builds an evidence record with credibility from its source kind.
func MakeEvidence(source records.Source, claim, quote, topic string) *records.Evidence {
	credibility, ok := evidence.KindCredibility[source.Kind]
	if !ok {
		credibility = 0.5
	}
	return &records.Evidence{
		Claim:       claim,
		Quote:       strings.TrimSpace(quote),
		Source:      source,
		Credibility: credibility,
		Topic:       topic,
		RetrievedAt: records.NowISO(),
	}
}

var whitespace = regexp.MustCompile(`\s+`)

// Sentences splits text into sentences longer than 40 runes.
func Sentences(text string) []string {
	text = strings.TrimSpace(whitespace.ReplaceAllString(text, " "))
	var out []string
	start := 0
	for i := 0; i < len(text); i++ {
		c := text[i]
		if c != '.' && c != '!' && c != '?' {
			continue
		}
		j := i + 1
		for j < len(text) && (text[j] == ' ' || text[j] == '\t' || text[j] == '\n' || text[j] == '\r') {
			j++
		}
		if j == i+1 {
			continue
		}
		if sentence := strings.TrimSpace(text[start : i+1]); utf8.RuneCountInString(sentence) > 40 {
			out = append(out, sentence)
		}
		start = j
		i = j - 1
	}
	if start < len(text) {
		if sentence := strings.TrimSpace(text[start:]); utf8.RuneCountInString(sentence) > 40 {
			out = append(out, sentence)
		}
	}
	return out
}

var (
	patternCache sync.Map // map[string]*regexp.Regexp
	alnumRE      = regexp.MustCompile(`^[a-z0-9]$`)
)

// Relevance counts how many distinct terms occur in text (whole terms, not
// substrings).
func Relevance(text string, terms []string) int {
	low := strings.ToLower(text)
	count := 0
	for term := range uniqueTerms(terms) {
		if termMatches(termPattern(term), low) {
			count++
		}
	}
	return count
}

func termPattern(term string) *regexp.Regexp {
	if cached, ok := patternCache.Load(term); ok {
		return cached.(*regexp.Regexp)
	}
	parts := strings.FieldsFunc(term, func(r rune) bool { return r == ' ' || r == '-' || r == '\t' })
	for i, part := range parts {
		parts[i] = regexp.QuoteMeta(part)
	}
	pattern := strings.Join(parts, `[\s-]+`)
	if pattern == "" {
		pattern = `(?!)`
	}
	compiled := regexp.MustCompile(`(?i)` + pattern)
	actual, _ := patternCache.LoadOrStore(term, compiled)
	return actual.(*regexp.Regexp)
}

func termMatches(pattern *regexp.Regexp, low string) bool {
	for _, loc := range pattern.FindAllStringIndex(low, -1) {
		beforeOK := loc[0] == 0 || !alnumRE.MatchString(low[loc[0]-1:loc[0]])
		afterOK := loc[1] == len(low) || !alnumRE.MatchString(low[loc[1]:loc[1]+1])
		if beforeOK && afterOK {
			return true
		}
	}
	return false
}

var keywordRE = regexp.MustCompile(`[a-zA-Z][a-zA-Z0-9\-]{3,}`)

var stopWords = map[string]struct{}{
	"what": {}, "which": {}, "how": {}, "does": {}, "the": {}, "and": {}, "for": {},
	"with": {}, "that": {}, "this": {}, "from": {}, "into": {}, "about": {},
	"being": {}, "asked": {}, "would": {}, "could": {}, "should": {}, "there": {},
	"describe": {}, "step": {}, "reported": {}, "known": {}, "require": {},
	"requires": {}, "implement": {}, "implementation": {}, "faithful": {},
	"failure": {}, "modes": {}, "limitations": {}, "trade-offs": {},
	"tradeoffs": {}, "benchmarks": {}, "results": {}, "method": {}, "system": {},
	"paper": {}, "core": {}, "have": {}, "been": {}, "are": {}, "was": {},
	"were": {}, "investigate": {}, "specifically": {}, "published": {},
	"using": {}, "used": {}, "models": {}, "model": {},
}

// Keywords extracts up to eight searchable terms from a question.
func Keywords(question string) []string {
	seen := map[string]struct{}{}
	var out []string
	for _, word := range keywordRE.FindAllString(strings.ToLower(question), -1) {
		if _, exists := seen[word]; exists {
			continue
		}
		seen[word] = struct{}{}
		if _, stop := stopWords[word]; stop {
			continue
		}
		out = append(out, word)
		if len(out) == 8 {
			break
		}
	}
	return out
}

// IsRelevant gates a source using exact-term overlap rather than substring
// matches. An optional minHits overrides the default threshold.
func IsRelevant(text string, terms []string, minHits ...int) bool {
	unique := uniqueTerms(terms)
	if len(unique) == 0 {
		return true
	}
	required := min(len(unique), max(2, (len(unique)+2)/3))
	if len(minHits) > 0 {
		required = minHits[0]
	}
	return Relevance(text, terms) >= min(required, len(unique))
}

// TopSentences returns the most relevant distinct sentences, best first.
func TopSentences(text string, terms []string, limit int) []string {
	unique := map[string]string{}
	var order []string
	for _, sentence := range Sentences(text) {
		key := strings.ToLower(sentence)
		if _, exists := unique[key]; exists {
			continue
		}
		unique[key] = sentence
		order = append(order, key)
	}
	type scored struct {
		sentence  string
		relevance int
	}
	candidates := make([]scored, 0, len(order))
	for _, key := range order {
		sentence := unique[key]
		candidates = append(candidates, scored{sentence, Relevance(sentence, terms)})
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		if candidates[i].relevance != candidates[j].relevance {
			return candidates[i].relevance > candidates[j].relevance
		}
		return len(candidates[i].sentence) < len(candidates[j].sentence)
	})
	var out []string
	for _, candidate := range candidates {
		if candidate.relevance == 0 {
			continue
		}
		out = append(out, candidate.sentence)
		if len(out) == limit {
			break
		}
	}
	return out
}

func uniqueTerms(terms []string) map[string]struct{} {
	unique := map[string]struct{}{}
	for _, term := range terms {
		unique[term] = struct{}{}
	}
	return unique
}
