import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { before, test } from "node:test";
import oniguruma from "vscode-oniguruma";
import textmate from "vscode-textmate";

const require = createRequire(import.meta.url);
let grammar;

before(async () => {
  const wasm = await readFile(
    require.resolve("vscode-oniguruma/release/onig.wasm")
  );
  await oniguruma.loadWASM(
    wasm.buffer.slice(wasm.byteOffset, wasm.byteOffset + wasm.byteLength)
  );
  const manifest = JSON.parse(
    await readFile(new URL("../package.json", import.meta.url), "utf8")
  );
  const contribution = manifest.contributes.grammars.find(
    (entry) => entry.language === "verona"
  );
  const registry = new textmate.Registry({
    onigLib: Promise.resolve({
      createOnigScanner: (patterns) => new oniguruma.OnigScanner(patterns),
      createOnigString: (value) => new oniguruma.OnigString(value)
    }),
    loadGrammar: async (scopeName) => {
      if (scopeName !== contribution.scopeName)
        return null;
      const path = new URL(`../${contribution.path}`, import.meta.url);
      return textmate.parseRawGrammar(await readFile(path, "utf8"), path.pathname);
    }
  });
  grammar = await registry.loadGrammar(contribution.scopeName);
  assert.ok(grammar);
});

function tokenize(...lines) {
  let state = textmate.INITIAL;
  return lines.map((line) => {
    const result = grammar.tokenizeLine(line, state);
    state = result.ruleStack;
    return { line, tokens: result.tokens };
  });
}

function expectScope(result, text, scope) {
  const index = result.line.indexOf(text);
  assert.notEqual(index, -1, `Missing test text: ${text}`);
  const token = result.tokens.find(
    (entry) => entry.startIndex <= index && entry.endIndex > index
  );
  assert.ok(
    token?.scopes.includes(scope),
    `${JSON.stringify(text)} should have ${scope}, got ${token?.scopes}`
  );
}

test("compiler reserved words and booleans retain keyword highlighting", async () => {
  const source = await readFile(
    new URL("../../../vc/passes/parser.cc", import.meta.url), "utf8"
  );
  const words = [...source.matchAll(/"([a-z][a-z0-9_]*)\\\\b"\s*>>/g)]
    .map((match) => match[1]);
  assert.ok(words.length > 0, "No lexer words found; update the drift check.");
  for (const word of words) {
    const [line] = tokenize(word);
    assert.ok(
      line.tokens[0].scopes.some(
        (scope) => /^(?:keyword|storage|constant\.language)\./.test(scope)
      ),
      `Compiler word ${JSON.stringify(word)} needs highlighting; update the grammar.`
    );
  }
});

test("keywords, built-in types, and identifiers have distinct scopes", () => {
  const [line] = tokenize("let iffy: i32 = if true { self } else { false };");
  expectScope(line, "let", "storage.type.verona");
  expectScope(line, "iffy", "variable.other.verona");
  expectScope(line, "i32", "support.type.verona");
  expectScope(line, "if true", "keyword.control.verona");
  expectScope(line, "true", "constant.language.boolean.verona");
  expectScope(line, "self", "variable.language.verona");
  expectScope(line, "else", "keyword.control.verona");
  expectScope(line, "false", "constant.language.boolean.verona");
});

test("numeric literal forms are each a complete token", () => {
  const integers = ["0b10_01", "0o755", "0xCA_FE", "42", "1_000"];
  const floats = ["3.14", "1.0e-3", "0x1.fp+2"];
  const [line] = tokenize([...integers, ...floats].join(" "));
  for (const [values, scope] of [
    [integers, "constant.numeric.integer.verona"],
    [floats, "constant.numeric.float.verona"]
  ]) {
    for (const value of values) {
      expectScope(line, value, scope);
      const start = line.line.indexOf(value);
      const token = line.tokens.find((entry) => entry.startIndex === start);
      assert.equal(token.endIndex, start + value.length);
    }
  }
});

test("nested block comments remain comments until the outer closing delimiter", () => {
  const lines = tokenize(
    "/* outer",
    "  /* nested */ still a comment",
    "*/ let value = 1; // if false",
    "return value;"
  );
  expectScope(lines[1], "nested", "comment.block.verona");
  expectScope(lines[1], "still", "comment.block.verona");
  expectScope(lines[2], "let", "storage.type.verona");
  expectScope(lines[2], "if", "comment.line.double-slash.verona");
  expectScope(lines[3], "return", "keyword.control.verona");
});

test("escaped quotes and comment markers stay inside strings and characters", () => {
  const [line] = tokenize(String.raw`"say \"hello\" // /*" '\n' '\'' let done = true;`);
  expectScope(line, "hello", "string.quoted.double.verona");
  expectScope(line, "//", "string.quoted.double.verona");
  expectScope(line, String.raw`\"`, "constant.character.escape.verona");
  expectScope(line, String.raw`\n`, "constant.character.escape.verona");
  expectScope(line, String.raw`\'`, "constant.character.escape.verona");
  expectScope(line, "let", "storage.type.verona");
});

test("raw strings use matching apostrophe counts and do not process escapes", () => {
  const lines = tokenize(
    String.raw`let text = ''"raw \n /* if`,
    `short "' still raw`,
    `end"''; return true;`
  );
  expectScope(lines[0], String.raw`\n`, "string.quoted.other.raw.verona");
  expectScope(lines[0], "/*", "string.quoted.other.raw.verona");
  expectScope(lines[1], "still", "string.quoted.other.raw.verona");
  expectScope(lines[2], "end", "string.quoted.other.raw.verona");
  expectScope(lines[2], "return", "keyword.control.verona");
  const [single] = tokenize(`'"raw"' let next = 0;`);
  expectScope(single, "raw", "string.quoted.other.raw.verona");
  expectScope(single, "let", "storage.type.verona");
});

test("calls, generics, FFI, and symbolic operators are highlighted", () => {
  const [line] = tokenize(
    "use lib; once run[T](value: T) { :::printval(value); lib::call[T](value) != _ }"
  );
  expectScope(line, "use", "keyword.control.import.verona");
  expectScope(line, "once", "storage.modifier.verona");
  expectScope(line, "run", "entity.name.function.verona");
  expectScope(line, "printval", "support.function.builtin.verona");
  expectScope(line, "call", "entity.name.function.verona");
  expectScope(line, "!=", "keyword.operator.verona");
  expectScope(line, "_", "variable.language.anonymous.verona");
});

test("unfinished comments and strings recover when their closing delimiter is typed", () => {
  for (const [open, close, scope] of [
    ["/* pending", "*/", "comment.block.verona"],
    ['"pending', '"', "string.quoted.double.verona"],
    [`''"pending`, `"''`, "string.quoted.other.raw.verona"]
  ]) {
    const lines = tokenize(open, "if false", `${close} let ready = true;`);
    expectScope(lines[1], "if", scope);
    expectScope(lines[2], "let", "storage.type.verona");
  }
});
