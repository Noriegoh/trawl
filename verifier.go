// The verifier is the anti-slop gate: every citation marker in generated text
// must resolve to an evidence ID, and unsupported markers are removed.
package trawl

import (
	"fmt"
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/Noriegoh/trawl/internal/evidence"
)

// CitationRE matches an inline evidence citation such as [E12ab34cd56].
var CitationRE = regexp.MustCompile(`\[(E[0-9a-f]{10})\]`)

var wordRE = regexp.MustCompile(`[a-z0-9]{3,}`)

var verifierStopwords = map[string]struct{}{
	"about": {}, "after": {}, "also": {}, "and": {}, "are": {}, "because": {},
	"been": {}, "before": {}, "being": {}, "between": {}, "but": {}, "can": {},
	"could": {}, "does": {}, "during": {}, "each": {}, "from": {}, "have": {},
	"into": {}, "its": {}, "may": {}, "more": {}, "most": {}, "not": {}, "our": {},
	"over": {}, "such": {}, "than": {}, "that": {}, "the": {}, "their": {},
	"then": {}, "there": {}, "these": {}, "this": {}, "those": {}, "through": {},
	"under": {}, "use": {}, "using": {}, "was": {}, "were": {}, "which": {},
	"while": {}, "with": {}, "would": {},
}

// VerifyText returns cleaned text and a list of removed unknown citations.
func VerifyText(text string, store *evidence.Store) (string, []string) {
	problems := []string{}
	valid := map[string]bool{}
	for _, item := range store.Items() {
		valid[item.ID] = true
	}
	cleaned := CitationRE.ReplaceAllStringFunc(text, func(match string) string {
		id := CitationRE.FindStringSubmatch(match)[1]
		if valid[id] {
			return match
		}
		problems = append(problems, fmt.Sprintf("unknown citation %s removed", id))
		return ""
	})
	return cleaned, problems
}

// UncitedClaims roughly counts sentences that state something without a
// citation.
func UncitedClaims(text string) int {
	count := 0
	for _, rawLine := range strings.Split(text, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" || hasAnyPrefix(line, "#", "|", "-", ">", "```") ||
			utf8.RuneCountInString(line) < 80 {
			continue
		}
		for _, sentence := range splitSentences(line) {
			if utf8.RuneCountInString(sentence) > 80 && !CitationRE.MatchString(sentence) {
				count++
			}
		}
	}
	return count
}

// CitationSupportIssues flags citations whose evidence has little lexical
// overlap with the claim. This is a conservative warning heuristic, not
// semantic proof.
func CitationSupportIssues(text string, store *evidence.Store) []string {
	issues := []string{}
	for lineIndex, line := range strings.Split(text, "\n") {
		trimmed := strings.TrimLeft(line, " \t")
		if strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "```") {
			continue
		}
		for _, sentence := range splitSentences(line) {
			ids := CitationRE.FindAllStringSubmatch(sentence, -1)
			if len(ids) == 0 {
				continue
			}
			claimWords := contentWords(CitationRE.ReplaceAllString(sentence, ""))
			if len(claimWords) < 3 {
				continue
			}
			supported := false
			for _, idMatch := range ids {
				item := store.Get(idMatch[1])
				if item == nil {
					continue
				}
				evidenceWords := contentWords(item.Claim + " " + item.Quote)
				overlap := 0
				for word := range claimWords {
					if _, exists := evidenceWords[word]; exists {
						overlap++
					}
				}
				required := 2
				if len(claimWords) <= 5 {
					required = 1
				}
				if overlap >= required {
					supported = true
					break
				}
			}
			if !supported {
				short := strings.TrimSpace(sentence)
				if utf8.RuneCountInString(short) > 100 {
					short = string([]rune(short)[:100])
				}
				issues = append(issues, fmt.Sprintf(
					"line %d: citation has weak term overlap with claim: %s",
					lineIndex+1, short,
				))
			}
		}
	}
	return issues
}

func contentWords(text string) map[string]struct{} {
	words := map[string]struct{}{}
	for _, word := range wordRE.FindAllString(strings.ToLower(text), -1) {
		if _, stop := verifierStopwords[word]; !stop {
			words[word] = struct{}{}
		}
	}
	return words
}

// splitSentences splits after sentence punctuation followed by whitespace,
// matching the lookbehind used by the original implementation.
func splitSentences(text string) []string {
	var out []string
	start := 0
	for index := 0; index < len(text); index++ {
		character := text[index]
		if character != '.' && character != '!' && character != '?' {
			continue
		}
		next := index + 1
		for next < len(text) && isSpaceByte(text[next]) {
			next++
		}
		if next == index+1 {
			continue
		}
		out = append(out, text[start:index+1])
		start = next
		index = next - 1
	}
	if start < len(text) {
		out = append(out, text[start:])
	}
	return out
}

func isSpaceByte(character byte) bool {
	return character == ' ' || character == '\t' || character == '\n' || character == '\r'
}

func hasAnyPrefix(text string, prefixes ...string) bool {
	for _, prefix := range prefixes {
		if strings.HasPrefix(text, prefix) {
			return true
		}
	}
	return false
}
