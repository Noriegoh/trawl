package trawl

import (
	"encoding/json"
	"strconv"
	"strings"
)

// ParseJSON finds the first complete JSON object in text. Models sometimes
// wrap JSON in prose or Markdown fences; trailing text is ignored.
func ParseJSON(text string) map[string]any {
	for index := 0; index < len(text); index++ {
		if text[index] != '{' {
			continue
		}
		decoder := json.NewDecoder(strings.NewReader(text[index:]))
		var value map[string]any
		if err := decoder.Decode(&value); err == nil && value != nil {
			return value
		}
	}
	return nil
}

// StringList keeps only string entries from a decoded JSON array.
func StringList(value any) []string {
	raw, ok := value.([]any)
	if !ok {
		return []string{}
	}
	out := make([]string, 0, len(raw))
	for _, entry := range raw {
		if text, ok := entry.(string); ok {
			out = append(out, text)
		}
	}
	return out
}

// StringValue coerces a decoded JSON scalar to a string.
func StringValue(value any) string {
	switch typed := value.(type) {
	case string:
		return typed
	case float64:
		return strconv.FormatFloat(typed, 'f', -1, 64)
	case bool:
		if typed {
			return "true"
		}
		return "false"
	}
	return ""
}

func intPtr(value int) *int { return &value }
