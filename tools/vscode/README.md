# Verona for Visual Studio Code

**Current:** Syntax highlighting for `.v` files, comment toggling, bracket
matching, quote/bracket auto-closing, and brace-based indentation. The extension
is declarative: it does not run code, invoke the compiler, or require a Verona
build. Linting, completion, and semantic highlighting are not included.

The grammar covers keywords, built-in types, numeric literals, escaped strings,
characters, raw strings with matching apostrophe delimiters, nested block
comments, line comments, operators, and syntactically recognizable calls.
Names are highlighted lexically, without resolving their definitions.

## Install

The extension is not published to the Marketplace. To create a local VSIX,
install Node.js 22 or newer and npm, then run from the repository root:

```sh
cd tools/vscode
npm ci
npm test
npm run package
code --install-extension verona-language-0.1.0.vsix
```

Alternatively, run **Extensions: Install from VSIX...** in VS Code and select
the generated file. When working over WSL, SSH, or a container, install it in
that remote VS Code window.

Open a `.v` file and select **Verona** in the language-mode picker if necessary.
Other extensions may also claim `.v` (for example, Verilog or V). To choose
Verona explicitly, add this to your workspace settings:

```json
{
  "files.associations": {
    "*.v": "verona"
  }
}
```

Colors follow the active VS Code theme. The `verona-local` publisher identifier
is for local packaging; it does not imply a Marketplace publication.

## Development

From the repository root, open an Extension Development Host:

```sh
code --new-window --extensionDevelopmentPath="$PWD/tools/vscode" "$PWD"
```

No compilation or npm install is needed to try the grammar this way. Reload
the development window after changing the grammar.

`npm test` uses VS Code's TextMate tokenizer and Oniguruma engine to check
scopes, nested comments, raw-string delimiters, and recovery while editing.
Keep lexical rules aligned with [`parser.cc`](../../vc/passes/parser.cc);
contextual syntax is defined in
[`structure.cc`](../../vc/passes/structure.cc). Tests and development
dependencies are excluded from the VSIX.

CI tests and packages the extension on every PR to `main`. A drift check reads
reserved words and booleans from the compiler lexer and checks their actual
TextMate scopes. It does not automatically validate other syntax or contextual
words. Follow the [language and editor checklist](../../CONTRIBUTING.md#language-and-editor-changes)
when changing the language.

The VSIX includes the repository's [MIT license](../../LICENSE), preserving
its existing copyright notice.
