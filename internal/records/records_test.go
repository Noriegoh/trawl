package records

import "testing"

func TestMakeIDIsStableAndShapeValid(t *testing.T) {
	first := MakeID("https://example.test/paper", "A quoted sentence.")
	second := MakeID("https://example.test/paper", "A quoted sentence.")
	other := MakeID("https://example.test/paper", "A different sentence.")

	if first != second {
		t.Fatalf("MakeID is not deterministic: %q != %q", first, second)
	}
	if first == other {
		t.Fatalf("different quotes must produce different IDs: %q", first)
	}
	if len(first) != 11 || first[0] != 'E' {
		t.Fatalf("unexpected evidence ID shape: %q", first)
	}
}

func TestPaperPagesSplitsPageMarkers(t *testing.T) {
	paper := PaperDocument{FullText: "[page 1]\nfirst\n\f\n[page 2]\nsecond\n\f\n  "}
	pages := paper.Pages()
	if len(pages) != 2 {
		t.Fatalf("expected 2 pages, got %d: %#v", len(pages), pages)
	}
	if pages[1] != "[page 2]\nsecond" {
		t.Fatalf("unexpected second page: %q", pages[1])
	}
}

func TestNewSourceHasEmptyAuthors(t *testing.T) {
	source := NewSource("https://example.test", "title", "web")
	if source.Authors == nil {
		t.Fatal("Authors must be an empty slice, not nil, for JSON parity")
	}
}
