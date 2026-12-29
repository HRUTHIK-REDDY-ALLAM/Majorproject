// Runs the page's own rendering code outside a browser.
//
//   node render_page.js <app.js> <out dir> <file.json> [<file.json> ...]
//
// The page's script is loaded into a context whose `document` is a stand-in
// that accepts anything. Each file is a report, rendered with renderReport(),
// or names another of the page's functions to call (see below). The HTML
// produced is written to <out dir>/<file name>.html. The exit code is 1 if
// rendering threw, or left something in the page that only a bug leaves
// there ("undefined", "NaN", "[object Object]").

const fs = require('fs');
const path = require('path');
const vm = require('vm');

const [appPath, outDir, ...reportPaths] = process.argv.slice(2);
const code = fs.readFileSync(appPath, 'utf8');

function makeContext() {
    const elements = {};
    function element(id) {
        const store = {
            id, innerHTML: '', textContent: '', value: '', style: {}, dataset: {}, checked: false,
            files: [], children: [], options: [], disabled: false, scrollTop: 0, scrollHeight: 0,
            classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
        };
        return new Proxy(store, {
            get(target, prop) {
                if (prop in target) return target[prop];
                if (prop === 'querySelectorAll') return () => [];
                if (prop === 'querySelector' || prop === 'closest') return () => null;
                if (typeof prop === 'symbol') return undefined;
                return () => {};  // any method: addEventListener, focus, scrollIntoView ...
            },
            set(target, prop, value) { target[prop] = value; return true; },
        });
    }
    const document = {
        getElementById(id) { return elements[id] || (elements[id] = element(id)); },
        querySelectorAll() { return []; },
        querySelector() { return null; },
        addEventListener() {},
        createElement(tag) { return element('new-' + tag); },
        body: element('body'),
        documentElement: element('html'),
    };
    const storage = { getItem() { return null; }, setItem() {}, removeItem() {} };
    const context = {
        document, console, localStorage: storage, navigator: {},
        window: {
            scrollTo() {}, addEventListener() {}, print() {}, localStorage: storage,
            location: { hash: '', href: '', origin: 'http://localhost:8000' },
        },
        setTimeout() { return 0; }, clearTimeout() {}, setInterval() { return 0; },
        clearInterval() {}, alert() {}, confirm() { return true; }, URL, Blob: class {},
        FormData: class { append() {} },
        fetch: async () => ({ ok: true, status: 200, json: async () => ({}) }),
    };
    context.globalThis = context;
    vm.createContext(context);
    vm.runInContext(code, context, { filename: appPath });
    return { context, elements };
}

let failures = 0;
for (const reportPath of reportPaths) {
    const name = path.basename(reportPath, '.json');
    const job = JSON.parse(fs.readFileSync(reportPath, 'utf8'));
    // A file is a report, or {"__call": "<function of the page>", "__args": [...]}
    // for another view (the evidence browser, an answer). Such a function
    // returns its HTML; renderReport writes it into the page.
    const call = job.__call || 'renderReport';
    const { context, elements } = makeContext();
    context.__args = job.__call ? job.__args : [job, 'case-x'];
    let html = '';
    try {
        const returned = vm.runInContext(`${call}(...__args)`, context);
        html = typeof returned === 'string' ? returned
            : (elements.reportContent ? elements.reportContent.innerHTML : '');
    } catch (error) {
        console.log(`FAIL ${name}: ${call} threw: ${error.stack.split('\n').slice(0, 3).join(' | ')}`);
        failures += 1;
        continue;
    }
    fs.writeFileSync(path.join(outDir, name + '.html'), html, 'utf8');
    const problems = [];
    for (const bad of ['undefined', 'NaN', '[object Object]', '>null<', 'null%']) {
        const at = html.indexOf(bad);
        if (at >= 0) {
            const around = html.slice(Math.max(0, at - 90), at + 40).replace(/\s+/g, ' ');
            problems.push(`"${bad}" in: ...${around}...`);
        }
    }
    console.log(`${problems.length ? 'FAIL' : 'ok'} ${name}: ${html.length} characters`);
    for (const problem of problems) console.log('     ' + problem);
    failures += problems.length ? 1 : 0;
}
process.exit(failures ? 1 : 0);
