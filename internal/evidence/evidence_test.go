package evidence

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/Noriegoh/trawl/internal/records"
)

func ev(url, quote string) *records.Evidence {
	return &records.Evidence{
		Claim:  quote,
		Quote:  quote,
		Source: records.NewSource(url, "title", "arxiv"),
	}
}

func TestStoreDedupesIdenticalQuoteAndURL(t *testing.T) {
	store := New(nil)
	if !store.Add(ev("https://example.test/1", "same quote")) {
		t.Fatal("first item should be added")
	}
	if store.Add(ev("https://example.test/1", "same quote")) {
		t.Fatal("duplicate should be rejected")
	}
	if store.Len() != 1 {
		t.Fatalf("expected 1 item, got %d", store.Len())
	}
}

func TestStoreEnforcesDomainPolicy(t *testing.T) {
	store := New(nil, AllowedDomains([]string{"arxiv.org"}))
	if !store.Add(ev("https://arxiv.org/abs/1", "a")) {
		t.Fatal("allowed domain should be accepted")
	}
	if store.Add(ev("https://random.example/1", "b")) {
		t.Fatal("disallowed domain should be rejected")
	}
	if store.SourceCount() != 1 {
		t.Fatalf("expected 1 source, got %d", store.SourceCount())
	}

	excluding := New(nil, ExcludeDomains([]string{"spam.example"}))
	if !excluding.Add(ev("https://ok.example/1", "c")) {
		t.Fatal("non-excluded domain should be accepted")
	}
	if excluding.Add(ev("https://spam.example/2", "d")) {
		t.Fatal("excluded domain should be rejected")
	}
}

func TestStoreEnforcesSourceBudgetButKeepsExistingSources(t *testing.T) {
	store := New(nil, MaxSources(1))
	if !store.Add(ev("https://a.example/1", "x")) {
		t.Fatal("first source should be added")
	}
	if store.Add(ev("https://b.example/1", "y")) {
		t.Fatal("second source should exceed the budget")
	}
	if !store.Add(ev("https://a.example/1", "z")) {
		t.Fatal("the same source may still contribute evidence")
	}
	if store.SourceCount() != 1 {
		t.Fatalf("expected 1 source, got %d", store.SourceCount())
	}
}

func TestToJSONUsesNullPageAndEmptyAuthors(t *testing.T) {
	store := New(nil)
	item := ev("https://example.test/1", "quote")
	item.Source.Authors = nil
	store.Add(item)

	raw, err := store.ToJSON()
	if err != nil {
		t.Fatal(err)
	}
	var decoded []map[string]any
	if err := json.Unmarshal([]byte(raw), &decoded); err != nil {
		t.Fatal(err)
	}
	if page, present := decoded[0]["page"]; !present || page != nil {
		t.Fatalf("page should serialize as null, got %#v", page)
	}
	authors, ok := decoded[0]["source"].(map[string]any)["authors"].([]any)
	if !ok || len(authors) != 0 {
		t.Fatalf("authors should serialize as [], got %#v", decoded[0]["source"])
	}
}

func TestToMarkdownGroupsByTopicAndIncludesPage(t *testing.T) {
	store := New(nil)
	page := 3
	item := ev("https://example.test/1", "quote")
	item.Topic = "alpha"
	item.Page = &page
	store.Add(item)

	text := store.ToMarkdown()
	for _, want := range []string{"# Evidence store", "## alpha", "page 3", "https://example.test/1"} {
		if !strings.Contains(text, want) {
			t.Fatalf("markdown missing %q:\n%s", want, text)
		}
	}
}

func TestContradictionsFlagOpposingNegation(t *testing.T) {
	store := New(nil)
	store.Add(&records.Evidence{
		Claim:  "the erosion model does not conserve sediment volume",
		Quote:  "the erosion model does not conserve sediment volume",
		Source: records.NewSource("https://a.example/1", "a", "arxiv"), Topic: "mass",
	})
	store.Add(&records.Evidence{
		Claim:  "the erosion model conserves sediment volume",
		Quote:  "the erosion model conserves sediment volume",
		Source: records.NewSource("https://b.example/1", "b", "arxiv"), Topic: "mass",
	})
	if pairs := store.Contradictions(); len(pairs) != 1 {
		t.Fatalf("expected one candidate contradiction, got %d", len(pairs))
	}
}
