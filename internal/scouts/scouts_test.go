package scouts

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/Noriegoh/trawl/internal/records"
)

func TestRelevanceUsesWholeTermsNotSubstrings(t *testing.T) {
	terms := []string{"rope", "transformer", "long-context"}
	if got := Relevance("A rope method for long-context transformer models", terms); got != 3 {
		t.Fatalf("expected 3 relevant terms, got %d", got)
	}
	if got := Relevance("A telescope is used by former students", terms); got != 0 {
		t.Fatalf("substrings must not match, got %d", got)
	}
	if !IsRelevant("A rope method for long-context transformer models", terms) {
		t.Fatal("relevant text should pass the gate")
	}
	if IsRelevant("A rope telescope study of former students", terms) {
		t.Fatal("unrelated text should fail the gate")
	}
}

func TestHyphenatedQueryTermMatchesSpaces(t *testing.T) {
	if got := Relevance("long context models", []string{"long-context"}); got != 1 {
		t.Fatalf("expected hyphenated term to match spaces, got %d", got)
	}
}

func TestTopSentencesDedupesAndRanksRelevance(t *testing.T) {
	sentence := "Rotary embeddings improve long-context transformer position handling."
	text := sentence + " " + sentence + " A loosely related transformer model was discussed elsewhere."
	selected := TopSentences(text, []string{"rotary", "long-context"}, 3)
	if len(selected) != 1 {
		t.Fatalf("expected 1 selected sentence, got %d: %#v", len(selected), selected)
	}
	if selected[0] != sentence {
		t.Fatalf("unexpected selection: %q", selected[0])
	}
}

func arxivQueryFor(t *testing.T, anchor []string) string {
	t.Helper()
	var gotQuery string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotQuery = r.URL.Query().Get("search_query")
		_, _ = io.WriteString(w, `<feed xmlns="http://www.w3.org/2005/Atom"></feed>`)
	}))
	defer server.Close()
	previous := arxivAPI
	arxivAPI = server.URL
	t.Cleanup(func() { arxivAPI = previous })

	if _, err := ArxivScout("ignored", &Context{MaxPerSource: 3, Anchor: anchor}); err != nil {
		t.Fatal(err)
	}
	return gotQuery
}

func TestArxivSearchUsesEveryAnchorTermAsOR(t *testing.T) {
	got := arxivQueryFor(t, []string{"hydraulic", "erosion", "hydraulic"})
	if got != "all:hydraulic OR all:erosion" {
		t.Fatalf("unexpected arXiv query: %q", got)
	}
}

func TestArxivSearchIsNotTunedToAnyInstruction(t *testing.T) {
	// An unrelated domain must produce a sensible query with no code changes:
	// no modifier list may quietly drop or force terms.
	got := arxivQueryFor(t, []string{"quantum", "error", "correction"})
	if got != "all:quantum OR all:error OR all:correction" {
		t.Fatalf("unexpected arXiv query: %q", got)
	}
}

func TestSemanticScholarUsesTopicAndQuestionTerms(t *testing.T) {
	var gotQuery string
	previousGet := ssJSONGet
	previousHas := ssHasRequested
	previousInterval := ssRequestInterval
	ssJSONGet = func(rawURL string, _ ...RequestOptions) (map[string]any, error) {
		parsed, err := url.Parse(rawURL)
		if err != nil {
			return nil, err
		}
		gotQuery = parsed.Query().Get("query")
		return map[string]any{"data": []any{}}, nil
	}
	ssHasRequested = false
	ssRequestInterval = 0
	t.Cleanup(func() {
		ssJSONGet = previousGet
		ssHasRequested = previousHas
		ssRequestInterval = previousInterval
	})

	ctx := &Context{
		MaxPerSource: 3,
		Anchor:       []string{"advanced", "gpu-based", "hydraulic", "erosion", "simulation"},
	}
	question := "Which hydraulic erosion models use virtual-pipes and shallow-water schemes?"
	if _, err := SemanticScholarScout(question, ctx); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"hydraulic erosion", "virtual-pipes", "shallow-water"} {
		if !strings.Contains(gotQuery, want) {
			t.Fatalf("query %q missing %q", gotQuery, want)
		}
	}
}

func TestSemanticScholarRequestsAreSpaced(t *testing.T) {
	clock := 0.0
	var requestTimes []float64
	previousNow, previousSleep := ssNow, ssSleep
	previousGet, previousHas := ssJSONGet, ssHasRequested
	previousInterval := ssRequestInterval
	ssNow = func() time.Time { return time.Unix(0, int64(clock*float64(time.Second))) }
	ssSleep = func(delay time.Duration) { clock += delay.Seconds() }
	ssJSONGet = func(string, ...RequestOptions) (map[string]any, error) {
		requestTimes = append(requestTimes, clock)
		return map[string]any{"data": []any{}}, nil
	}
	ssHasRequested = false
	ssRequestInterval = time.Second
	t.Cleanup(func() {
		ssNow, ssSleep = previousNow, previousSleep
		ssJSONGet, ssHasRequested = previousGet, previousHas
		ssRequestInterval = previousInterval
	})

	if _, err := rateLimitedJSONGet("https://example.test/one"); err != nil {
		t.Fatal(err)
	}
	if _, err := rateLimitedJSONGet("https://example.test/two"); err != nil {
		t.Fatal(err)
	}
	if delta := requestTimes[1] - requestTimes[0]; delta < ssRequestInterval.Seconds() {
		t.Fatalf("requests were only %.2fs apart", delta)
	}
}

func TestSemanticScholarSendsAPIKeyAndLongerBackoff(t *testing.T) {
	t.Setenv("S2_API_KEY", "s2-secret")
	var gotHeaders map[string]string
	var gotBackoff time.Duration
	previousGet, previousHas := ssJSONGet, ssHasRequested
	previousInterval := ssRequestInterval
	ssJSONGet = func(_ string, options ...RequestOptions) (map[string]any, error) {
		gotHeaders = options[0].Headers
		gotBackoff = options[0].BackoffBase
		return map[string]any{"data": []any{}}, nil
	}
	ssHasRequested = false
	ssRequestInterval = 0
	t.Cleanup(func() {
		ssJSONGet, ssHasRequested = previousGet, previousHas
		ssRequestInterval = previousInterval
	})

	if _, err := rateLimitedJSONGet("https://example.test/search"); err != nil {
		t.Fatal(err)
	}
	if gotHeaders["x-api-key"] != "s2-secret" {
		t.Fatalf("unexpected headers: %#v", gotHeaders)
	}
	if gotBackoff != 5*time.Second {
		t.Fatalf("unexpected backoff: %v", gotBackoff)
	}
}

func TestWikipediaDiscardsMatchesWithoutTopicOverlap(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case strings.HasPrefix(r.URL.Path, "/search"):
			_, _ = io.WriteString(w, `{"query":{"search":[{"title":"Hydraulic cylinder"},{"title":"Hydraulic erosion"}]}}`)
		case strings.Contains(r.URL.Path, "Hydraulic_cylinder"):
			_, _ = io.WriteString(w, `{"extract":"A hydraulic cylinder converts fluid pressure into linear force.","content_urls":{"desktop":{"page":"https://example.test/cylinder"}}}`)
		default:
			_, _ = io.WriteString(w, `{"extract":"Hydraulic erosion transports soil and sediment in flowing water.","content_urls":{"desktop":{"page":"https://example.test/erosion"}}}`)
		}
	}))
	defer server.Close()
	previousSearch, previousSummary := wikipediaSearch, wikipediaSummary
	wikipediaSearch = server.URL + "/search?srsearch="
	wikipediaSummary = server.URL + "/summary/"
	t.Cleanup(func() {
		wikipediaSearch, wikipediaSummary = previousSearch, previousSummary
	})

	ctx := &Context{MaxPerSource: 3, Anchor: []string{"hydraulic", "erosion", "gpu"}}
	results, err := WikipediaScout("hydraulic erosion GPU simulation", ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 1 || results[0].Source.Title != "Hydraulic erosion" {
		t.Fatalf("unexpected results: %#v", results)
	}
}

func TestFetchPDFRetriesPublisherBlockWithBrowserAgent(t *testing.T) {
	var agents []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		agents = append(agents, r.UserAgent())
		if r.UserAgent() != BrowserUA {
			w.WriteHeader(http.StatusForbidden)
			return
		}
		_, _ = w.Write([]byte("%PDF-1.7 real pdf"))
	}))
	defer server.Close()

	data, err := FetchPDF(server.URL+"/paper.pdf", time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != "%PDF-1.7 real pdf" {
		t.Fatalf("unexpected data: %q", data)
	}
	if len(agents) != 2 || agents[0] != UserAgent || agents[1] != BrowserUA {
		t.Fatalf("unexpected agents: %#v", agents)
	}
}

func TestFetchPDFResolvesLandingPageToDeclaredPDF(t *testing.T) {
	var requests []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests = append(requests, r.URL.Path)
		if r.URL.Path == "/article" {
			_, _ = io.WriteString(w, `<html><head><meta name="citation_pdf_url" content="/downloads/article.pdf"></head></html>`)
			return
		}
		_, _ = w.Write([]byte("%PDF-1.7 resolved pdf"))
	}))
	defer server.Close()

	data, err := FetchPDF(server.URL+"/article", time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != "%PDF-1.7 resolved pdf" {
		t.Fatalf("unexpected data: %q", data)
	}
	if strings.Join(requests, ",") != "/article,/downloads/article.pdf" {
		t.Fatalf("unexpected requests: %#v", requests)
	}
}

func TestFetchPDFReportsNonPDFContent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, "<html>not a paper</html>")
	}))
	defer server.Close()

	if _, err := FetchPDF(server.URL+"/article", time.Second); err == nil ||
		!strings.Contains(err.Error(), "not a PDF") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestValidatePDFHeaderAndEOF(t *testing.T) {
	if err := validatePDF([]byte("\n\n\n\n\n")); err == nil ||
		!strings.Contains(err.Error(), "missing PDF header") {
		t.Fatalf("unexpected error: %v", err)
	}
	if err := validatePDF([]byte("%PDF-1.7\nincomplete")); err == nil ||
		!strings.Contains(err.Error(), "missing EOF marker") {
		t.Fatalf("unexpected error: %v", err)
	}
	if err := validatePDF([]byte("%PDF-1.7\nbody\n%%EOF")); err != nil {
		t.Fatalf("valid PDF header/EOF rejected: %v", err)
	}
}

func TestDocumentEvidenceSelectsOneSentencePerPage(t *testing.T) {
	paper := records.PaperDocument{
		Source: records.NewSource("https://example.test/paper", "paper", "arxiv"),
		FullText: "[page 1]\nHydraulic erosion transports sediment across the terrain surface.\n\f\n" +
			"[page 2]\nGPU compute shaders update the heightfield in parallel for every step.",
	}
	items := DocumentEvidence(paper, []string{"hydraulic", "erosion", "gpu", "heightfield"}, 5)
	if len(items) != 2 {
		t.Fatalf("expected one item per page, got %d: %#v", len(items), items)
	}
	pages := map[int]bool{}
	for _, item := range items {
		if item.Page == nil {
			t.Fatal("page evidence must carry a page number")
		}
		pages[*item.Page] = true
	}
	if !pages[1] || !pages[2] {
		t.Fatalf("unexpected pages: %#v", pages)
	}
}

func TestSentencesRequireMinimumLength(t *testing.T) {
	short := "Too short."
	long := "This sentence is deliberately long enough to pass the forty rune threshold."
	got := Sentences(short + " " + long)
	if len(got) != 1 || got[0] != long {
		t.Fatalf("unexpected sentences: %#v", got)
	}
}

func TestFileURLUsesWindowsPathForm(t *testing.T) {
	got := FileURL(`C:\Users\norie\paper.pdf`)
	if !strings.HasPrefix(got, "file:///") || !strings.Contains(got, "paper.pdf") {
		t.Fatalf("unexpected file URL: %q", got)
	}
}

func TestShortHashIsDeterministic(t *testing.T) {
	if shortHash("same") != shortHash("same") {
		t.Fatal("shortHash must be deterministic")
	}
	if len(shortHash("same")) != 10 {
		t.Fatalf("unexpected hash length: %q", shortHash("same"))
	}
}

func TestDuckDuckGoParsesUnwrapsAndLimitsResults(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.URL.Query().Get("q"); got != "rope scaling" {
			t.Errorf("unexpected query: %q", got)
		}
		io.WriteString(w, `<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpaper&amp;rut=abc">Example <b>Paper</b></a>
<a class="result__a" href="https://direct.example/x">Direct</a>
<a class="result__a" href="https://direct.example/x">Duplicate</a>`)
	}))
	defer server.Close()
	old := duckDuckGoURL
	duckDuckGoURL = server.URL + "/html/"
	defer func() { duckDuckGoURL = old }()

	results, err := duckDuckGo("rope scaling", 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 2 {
		t.Fatalf("expected 2 unique results, got %#v", results)
	}
	if results[0].URL != "https://example.com/paper" || results[0].Title != "Example Paper" {
		t.Fatalf("unexpected first result: %#v", results[0])
	}
	if results[1].URL != "https://direct.example/x" {
		t.Fatalf("unexpected second result: %#v", results[1])
	}
}

func TestPageTextPrefersHTTPWhenEnoughText(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "<html><body><p>"+strings.Repeat("useful evidence text ", 30)+"</p></body></html>")
	}))
	defer server.Close()
	oldLook, oldRun := lookPath, runAgentBrowser
	lookPath = func(string) (string, error) { return "agent-browser", nil }
	runAgentBrowser = func(context.Context, string, ...string) ([]byte, error) {
		t.Fatal("agent-browser should not be used when HTTP returns text")
		return nil, nil
	}
	defer func() { lookPath, runAgentBrowser = oldLook, oldRun }()

	if got := pageText(server.URL); !strings.Contains(got, "useful evidence text") {
		t.Fatalf("unexpected page text: %q", got)
	}
}

func TestPageTextFallsBackToAgentBrowser(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "blocked", http.StatusForbidden)
	}))
	defer server.Close()
	oldLook, oldRun := lookPath, runAgentBrowser
	lookPath = func(string) (string, error) { return "agent-browser", nil }
	var args []string
	runAgentBrowser = func(_ context.Context, _ string, got ...string) ([]byte, error) {
		args = got
		return []byte("rendered page text"), nil
	}
	defer func() { lookPath, runAgentBrowser = oldLook, oldRun }()

	if got := pageText(server.URL); got != "rendered page text" {
		t.Fatalf("unexpected fallback text: %q", got)
	}
	if len(args) != 2 || args[0] != "read" || args[1] != server.URL {
		t.Fatalf("unexpected agent-browser args: %#v", args)
	}
}

func TestPageTextWithoutAgentBrowserKeepsHTTPText(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "<html><body>short</body></html>")
	}))
	defer server.Close()
	oldLook := lookPath
	lookPath = func(string) (string, error) { return "", errors.New("not found") }
	defer func() { lookPath = oldLook }()

	if got := pageText(server.URL); got != "short" {
		t.Fatalf("unexpected text: %q", got)
	}
}
