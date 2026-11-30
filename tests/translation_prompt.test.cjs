// Run: node --test tests/translation_prompt.test.cjs
// Exercises the production translation function without a running LLM.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '..', 'local_translator.html'), 'utf8');
const start = html.indexOf('const MD_RULE = ');
const end = html.indexOf('        // UI adapter:', start);
assert.ok(start >= 0 && end > start, 'Translation core not found');
const source = html.slice(start, end) + '\nthis.translateRequest = translateRequest;';
const ctx = {};
vm.runInNewContext(source, ctx, { timeout: 1000 });
const pair = { srcName: 'English', srcCode: 'en', tgtName: 'Spanish', tgtCode: 'es' };
async function capture({ model, markdown = false, languages = pair, text = 'Hello' } = {}) {
  let messages, streaming;
  const result = await ctx.translateRequest({ text, languages, model, markdown }, async (m, s) => {
    messages = m; streaming = s; return 'mock translation';
  });
  assert.equal(result, 'mock translation');
  assert.equal(streaming, true);
  assert.equal(messages.length, 1);
  assert.equal(messages[0].role, 'user');
  return messages[0].content;
}
test('TranslateGemma sends explicit language pair and source text', async () => {
  const prompt = await capture({ model: 'TranslateGemma-4B-Q4_K_M.gguf' });
  assert.match(prompt, /English \(en\).*Spanish \(es\)/);
  assert.ok(prompt.endsWith('Hello'));
});
test('TranslateGemma Markdown includes preservation instructions', async () => {
  const md = '# Title\n\n- **Bold** [link](https://example.org)';
  const prompt = await capture({ model: 'translategemma-4b', markdown: true, text: md });
  assert.match(prompt, /Preserve ALL Markdown syntax/);
  assert.ok(prompt.endsWith(md));
});
test('TranslateGemma plain text omits Markdown-only instructions', async () => {
  assert.doesNotMatch(await capture({ model: 'translategemma-4b' }), /Preserve ALL Markdown syntax/);
});
test('Generic models allow automatic source detection', async () => {
  const prompt = await capture({ model: 'other-model', languages: { tgtName: 'Spanish', tgtCode: 'es' } });
  assert.match(prompt, /Translate the following text into Spanish/);
});
test('TranslateGemma rejects missing source language', async () => {
  await assert.rejects(() => capture({ model: 'translategemma', languages: { tgtName: 'Spanish', tgtCode: 'es' } }), /requires a source language/);
});
test('Invalid translation inputs fail before calling transport', async () => {
  await assert.rejects(() => capture({ languages: null }), /Invalid translation request/);
});

test('TranslateGemma keeps multilingual Unicode text in the prompt', async () => {
  const source = '¿Qué tal? 日本語 😀';
  const prompt = await capture({ model: 'TranslateGemma-4B', text: source });
  assert.ok(prompt.endsWith(source));
});
test('TranslateGemma Markdown preserves fenced-code source in the prompt', async () => {
  const source = ['# Encabezado', '', '```js', 'const x = 1;', '```'].join('\\n');
  const prompt = await capture({ model: 'TranslateGemma-4B', markdown: true, text: source });
  assert.ok(prompt.endsWith(source));
  assert.match(prompt, /fenced code blocks/);
});
