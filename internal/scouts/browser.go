package scouts

// Optional integration with the independently installed agent-browser CLI.
// trawl never bundles it: when it is on PATH, hard-to-fetch pages are read
// through it; otherwise the scout keeps its pure-HTTP behavior.

import (
	"bytes"
	"context"
	"os/exec"
	"strings"
	"time"
)

const maxAgentBrowserChars = 400_000

// Overridable in tests.
var (
	lookPath        = exec.LookPath
	runAgentBrowser = defaultRunAgentBrowser
)

// agentBrowserRead reads a URL through agent-browser. It returns ok=false
// when the CLI is not installed, timed out, or produced no text.
func agentBrowserRead(rawURL string) (string, bool) {
	path, err := lookPath("agent-browser")
	if err != nil {
		return "", false
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	output, err := runAgentBrowser(ctx, path, "read", rawURL)
	text := strings.TrimSpace(string(output))
	if text == "" || (err != nil && ctx.Err() != nil) {
		return "", false
	}
	return text, true
}

func defaultRunAgentBrowser(ctx context.Context, path string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, path, args...)
	capped := &cappedBuffer{limit: maxAgentBrowserChars}
	cmd.Stdout = capped
	err := cmd.Run()
	return capped.buf.Bytes(), err
}

// cappedBuffer keeps at most limit bytes while always reporting a full write,
// so the child process is not killed by a short write.
type cappedBuffer struct {
	buf   bytes.Buffer
	limit int
}

func (c *cappedBuffer) Write(p []byte) (int, error) {
	if remaining := c.limit - c.buf.Len(); remaining > 0 {
		if len(p) > remaining {
			c.buf.Write(p[:remaining])
		} else {
			c.buf.Write(p)
		}
	}
	return len(p), nil
}
