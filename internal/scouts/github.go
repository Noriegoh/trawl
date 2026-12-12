package scouts

import (
	"fmt"
	"net/url"
	"os"
	"strings"

	"github.com/Noriegoh/trawl/internal/records"
)

// githubSearch is a variable so tests can point it at a local server.
var githubSearch = "https://api.github.com/search/repositories?sort=stars&per_page=%d&q="

// GitHubScout finds repositories whose README describes the topic.
func GitHubScout(question string, ctx *Context) ([]*records.Evidence, error) {
	terms := Keywords(question)
	queryTerms := firstN(terms, 4)
	query := strings.Join(queryTerms, " ")
	if query == "" {
		query = question
	}
	rawURL := fmt.Sprintf(githubSearch, ctx.MaxPerSource*2) + url.QueryEscape(query)
	options := RequestOptions{}
	if token := strings.TrimSpace(os.Getenv("GITHUB_TOKEN")); token != "" {
		// Unauthenticated search is rate limited to a few requests per minute.
		options.Headers = map[string]string{
			"Authorization": "Bearer " + token,
			"Accept":        "application/vnd.github+json",
		}
	}
	data, err := JSONGet(rawURL, options)
	if err != nil {
		return nil, err
	}
	scoring := ctx.Anchor
	if len(scoring) == 0 {
		scoring = terms
	}
	items, _ := data["items"].([]any)
	out := []*records.Evidence{}
	for _, rawItem := range items {
		if len(out) >= ctx.MaxPerSource {
			break
		}
		repo, ok := rawItem.(map[string]any)
		if !ok {
			continue
		}
		fullName, _ := repo["full_name"].(string)
		branch, _ := repo["default_branch"].(string)
		if branch == "" {
			branch = "main"
		}
		readmeText := readme(fullName, branch)
		if readmeText == "" {
			continue
		}
		htmlURL, _ := repo["html_url"].(string)
		updatedAt, _ := repo["updated_at"].(string)
		year := ""
		if len(updatedAt) >= 4 {
			year = updatedAt[:4]
		}
		source := records.Source{
			URL:     htmlURL,
			Title:   fullName,
			Kind:    "github",
			Authors: []string{nestedString(repo, "owner", "login")},
			Year:    year,
		}
		topic := "general"
		if len(scoring) > 0 {
			topic = scoring[0]
		}
		for _, sentence := range TopSentences(readmeText, scoring, 1) {
			out = append(out, MakeEvidence(source, sentence, sentence, topic))
		}
	}
	return out, nil
}

func readme(fullName, branch string) string {
	for _, name := range []string{"README.md", "README.rst", "readme.md"} {
		rawURL := fmt.Sprintf(
			"https://raw.githubusercontent.com/%s/%s/%s", fullName, branch, name,
		)
		data, err := HTTPGet(rawURL)
		if err == nil {
			return string(data)
		}
	}
	return ""
}

func firstN(values []string, n int) []string {
	if len(values) > n {
		return values[:n]
	}
	return values
}
