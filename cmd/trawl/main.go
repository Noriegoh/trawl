// Command trawl runs the trawl research agent.
package main

import (
	"fmt"
	"os"

	"github.com/Noriegoh/trawl/internal/cli"
)

func main() {
	if err := cli.New().Execute(); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}
