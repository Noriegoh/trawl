package trawl

import _ "embed"

// SkillMarkdown is the agent skill installed by `trawl setup` and packaged in
// the agent plugin.
//
//go:embed agent-plugin/skills/trawl/SKILL.md
var SkillMarkdown string
