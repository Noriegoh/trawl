package config

import (
	"errors"
	"io/fs"
	"os"
	"strings"
)

// ReadDotEnv parses KEY=VALUE pairs from path without touching the
// environment. A missing file returns an empty map.
func ReadDotEnv(path string) (map[string]string, error) {
	values := map[string]string{}
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return values, nil
		}
		return nil, err
	}
	for _, raw := range strings.Split(strings.TrimPrefix(string(data), "\ufeff"), "\n") {
		key, value, ok := parseDotEnvLine(raw)
		if ok {
			values[key] = value
		}
	}
	return values, nil
}

// QuoteDotEnvValue renders value as a double-quoted dotenv value.
func QuoteDotEnvValue(value string) string {
	replacer := strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`, "\r", `\r`, "\t", `\t`)
	return `"` + replacer.Replace(value) + `"`
}

// LoadDotEnv reads KEY=VALUE pairs from path and sets each one that is not
// already present in the environment, so real environment variables always
// win. A missing file is not an error. Supported syntax: blank lines, #
// comments, an optional "export " prefix, single/double quoted values, and
// inline comments after unquoted values.
func LoadDotEnv(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil
		}
		return err
	}
	for _, raw := range strings.Split(strings.TrimPrefix(string(data), "\ufeff"), "\n") {
		key, value, ok := parseDotEnvLine(raw)
		if !ok {
			continue
		}
		if _, exists := os.LookupEnv(key); exists {
			continue
		}
		if err := os.Setenv(key, value); err != nil {
			return err
		}
	}
	return nil
}

func parseDotEnvLine(raw string) (key, value string, ok bool) {
	line := strings.TrimSpace(raw)
	if line == "" || strings.HasPrefix(line, "#") {
		return "", "", false
	}
	line = strings.TrimPrefix(line, "export ")
	equals := strings.Index(line, "=")
	if equals <= 0 {
		return "", "", false
	}
	key = strings.TrimSpace(line[:equals])
	if key == "" || strings.ContainsAny(key, " \t") {
		return "", "", false
	}
	value = strings.TrimSpace(line[equals+1:])
	if len(value) >= 2 && (value[0] == '"' || value[0] == '\'') && value[len(value)-1] == value[0] {
		if value[0] == '"' {
			replacer := strings.NewReplacer(`\n`, "\n", `\r`, "\r", `\t`, "\t", `\"`, `"`, `\\`, `\`)
			value = replacer.Replace(value[1 : len(value)-1])
		} else {
			value = value[1 : len(value)-1]
		}
		return key, value, true
	}
	// Unquoted values end at an inline comment.
	if index := strings.Index(value, " #"); index >= 0 {
		value = strings.TrimSpace(value[:index])
	}
	return key, value, true
}
