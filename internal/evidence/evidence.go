// Package evidence implements the evidence store: dedupe, credibility,
// contradiction hints, and serialization.
package evidence

import (
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/Noriegoh/trawl/internal/records"
)

// KindCredibility is higher for sources more trustworthy for algorithm-level
// claims.
var KindCredibility = map[string]float64{
	"arxiv":            0.9,
	"semantic_scholar": 0.85,
	"pdf":              0.8,
	"github":           0.75,
	"wikipedia":        0.6,
	"web":              0.5,
}

// Store is an ordered, deduplicated evidence collection with source budgets
// and domain policy.
type Store struct {
	items          map[string]*records.Evidence
	order          []string
	MaxSources     int
	AllowedDomains []string
	ExcludeDomains []string
}

// Option configures a Store.
type Option func(*Store)

// MaxSources caps the number of unique sources (0 = unlimited).
func MaxSources(n int) Option { return func(s *Store) { s.MaxSources = n } }

// AllowedDomains restricts evidence to these hosts (empty = unrestricted).
func AllowedDomains(domains []string) Option {
	return func(s *Store) { s.AllowedDomains = domains }
}

// ExcludeDomains rejects evidence from these hosts.
func ExcludeDomains(domains []string) Option {
	return func(s *Store) { s.ExcludeDomains = domains }
}

// New builds a store, adding any items given.
func New(items []*records.Evidence, opts ...Option) *Store {
	store := &Store{items: map[string]*records.Evidence{}}
	for _, opt := range opts {
		opt(store)
	}
	for _, item := range items {
		store.Add(item)
	}
	return store
}

// Add records evidence. It returns false when the item is a duplicate,
// excluded by domain policy, or over the source budget.
func (s *Store) Add(e *records.Evidence) bool {
	if e.Source.Authors == nil {
		e.Source.Authors = []string{}
	}
	u := e.Source.URL
	isLocalFile := strings.HasPrefix(u, "file://")
	if !isLocalFile && len(s.ExcludeDomains) > 0 && hostMatches(u, s.ExcludeDomains) {
		return false
	}
	if !isLocalFile && len(s.AllowedDomains) > 0 && !hostMatches(u, s.AllowedDomains) {
		return false
	}
	key := records.MakeID(u, e.Quote)
	if _, exists := s.items[key]; exists {
		return false
	}
	if s.MaxSources > 0 && !s.hasSource(u) && s.SourceCount() >= s.MaxSources {
		return false
	}
	e.ID = key
	s.items[key] = e
	s.order = append(s.order, key)
	return true
}

func (s *Store) hasSource(u string) bool {
	for _, item := range s.items {
		if item.Source.URL == u {
			return true
		}
	}
	return false
}

// Len is the number of evidence items.
func (s *Store) Len() int { return len(s.items) }

// Items returns evidence in insertion order.
func (s *Store) Items() []*records.Evidence {
	items := make([]*records.Evidence, 0, len(s.order))
	for _, key := range s.order {
		items = append(items, s.items[key])
	}
	return items
}

// Get resolves an evidence ID.
func (s *Store) Get(id string) *records.Evidence { return s.items[id] }

// ByTopic groups evidence by topic.
func (s *Store) ByTopic() map[string][]*records.Evidence {
	grouped := map[string][]*records.Evidence{}
	for _, item := range s.Items() {
		topic := item.Topic
		if topic == "" {
			topic = "general"
		}
		grouped[topic] = append(grouped[topic], item)
	}
	return grouped
}

// SourceCount is the number of unique source URLs.
func (s *Store) SourceCount() int {
	seen := map[string]struct{}{}
	for _, item := range s.items {
		seen[item.Source.URL] = struct{}{}
	}
	return len(seen)
}

// Contradictions flags same-topic evidence pairs with opposing negation
// markers. This is a heuristic for the analyst to inspect, not proof.
func (s *Store) Contradictions() [][2]*records.Evidence {
	items := s.Items()
	var pairs [][2]*records.Evidence
	for i, a := range items {
		for _, b := range items[i+1:] {
			if a.Topic != b.Topic || a.Source.URL == b.Source.URL {
				continue
			}
			if opposed(a.Claim, b.Claim) {
				pairs = append(pairs, [2]*records.Evidence{a, b})
			}
		}
	}
	return pairs
}

// ToMarkdown renders the human-readable evidence store.
func (s *Store) ToMarkdown() string {
	var lines []string
	lines = append(lines, "# Evidence store", "")
	grouped := s.ByTopic()
	topics := make([]string, 0, len(grouped))
	for topic := range grouped {
		topics = append(topics, topic)
	}
	sort.Strings(topics)
	for _, topic := range topics {
		lines = append(lines, "## "+topic, "")
		for _, e := range grouped[topic] {
			lines = append(lines, fmt.Sprintf(
				"- **%s** (%s, credibility %.2f) %s",
				e.ID, e.Source.Kind, e.Credibility, e.Claim,
			))
			lines = append(lines, "  > "+e.Quote)
			if e.Page != nil {
				lines = append(lines, fmt.Sprintf("  > - page %d", *e.Page))
			}
			lines = append(lines, fmt.Sprintf("  > - %s - %s", e.Source.Title, e.Source.URL))
		}
		lines = append(lines, "")
	}
	return strings.Join(lines, "\n")
}

// ToJSON renders the machine-readable evidence store.
func (s *Store) ToJSON() (string, error) {
	items := s.Items()
	for _, item := range items {
		if item.Source.Authors == nil {
			item.Source.Authors = []string{}
		}
	}
	data, err := json.MarshalIndent(items, "", "  ")
	if err != nil {
		return "", err
	}
	return string(data), nil
}

// Save writes evidence.json and evidence.md into dir.
func (s *Store) Save(dir string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	asJSON, err := s.ToJSON()
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "evidence.json"), []byte(asJSON), 0o644); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "evidence.md"), []byte(s.ToMarkdown()), 0o644)
}

var negations = []string{"no ", "not ", "never", "fails", "worse", "doesn't", "cannot"}

func hostMatches(rawURL string, domains []string) bool {
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return false
	}
	host := strings.ToLower(parsed.Hostname())
	for _, domain := range domains {
		d := strings.ToLower(domain)
		if host == d || strings.HasSuffix(host, "."+d) {
			return true
		}
	}
	return false
}

func opposed(a, b string) bool {
	aLow, bLow := strings.ToLower(a), strings.ToLower(b)
	aNeg := containsAny(aLow, negations)
	bNeg := containsAny(bLow, negations)
	if aNeg == bNeg {
		return false
	}
	wordsA := longWords(aLow)
	wordsB := longWords(bLow)
	shared := 0
	for word := range wordsA {
		if _, ok := wordsB[word]; ok {
			shared++
		}
	}
	return shared >= 3
}

func containsAny(text string, markers []string) bool {
	for _, marker := range markers {
		if strings.Contains(text, marker) {
			return true
		}
	}
	return false
}

func longWords(text string) map[string]struct{} {
	words := map[string]struct{}{}
	for _, word := range strings.Fields(text) {
		if len([]rune(word)) > 4 {
			words[word] = struct{}{}
		}
	}
	return words
}
