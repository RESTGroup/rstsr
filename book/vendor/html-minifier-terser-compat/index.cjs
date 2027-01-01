// Delegate to maintained html-minifier, which has fixes for the
// html-minifier-terser advisories, translating options the consumers use.
const RENAMED_OPTIONS = {
  sortClassName: "sortClassNames",
};

const TYPE_ATTRIBUTE_OPTIONS = [
  "removeScriptTypeAttributes",
  "removeStyleLinkTypeAttributes",
];

function translateOptions(options = {}) {
  const translated = { ...options };
  for (const [oldName, newName] of Object.entries(RENAMED_OPTIONS)) {
    if (oldName in translated) {
      translated[newName] = translated[oldName];
      delete translated[oldName];
    }
  }
  const removeDefaultTypes = TYPE_ATTRIBUTE_OPTIONS.some(
    (name) => translated[name] === true,
  );
  for (const name of TYPE_ATTRIBUTE_OPTIONS) delete translated[name];
  if (removeDefaultTypes) translated.removeDefaultTypeAttributes = true;
  return translated;
}

async function minify(html, options) {
  const { minify: minifyHtml } = await import("html-minifier");
  return minifyHtml(html, translateOptions(options));
}

module.exports = { minify };
