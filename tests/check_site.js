/* Optional offline test of all replay steps with a minimal DOM adapter. */
const fs = require("node:fs"), assert = require("node:assert/strict"), vm = require("node:vm");
const source = fs.readFileSync("docs/index.html", "utf8");
const elems = Object.fromEntries([...source.matchAll(/\bid=([A-Za-z0-9]+)/g)]
    .map(m => [m[1], {hidden: m[1] === "persian", innerHTML:"", textContent:"", style:{}}]));
let pending;
const env = {document: {getElementById: id => elems[id], querySelectorAll: () => []},
    setTimeout: fn => {pending = fn}, clearTimeout: () => {pending = undefined},
    window: {addEventListener: () => {}}, location: {hash:"#pair-27"}};
vm.createContext(env);
vm.runInContext(source.split("<script>")[1].split("</script>")[0], env);
assert.equal(elems.time.textContent, "Block 27 / 37");
assert.equal((elems.report.innerHTML.match(/class="yes"/g) || []).length, 6);
for (const k of ["pair", "hold", "natural"]) {
    elems.path.onchange({target:{value:k}});
    for (let t=0;t<38;t++) {
        elems.slider.oninput({target:{value:t}});
        assert.equal(elems.time.textContent, "Block "+t+" / 37");
        for (const id of ["graph","report","controls","det"]) {
            assert(!/NaN|undefined|Infinity/.test(elems[id].innerHTML));
        }
    }
}
elems.fa.onclick();
assert.equal(elems.persian.hidden, false);
elems.play.onclick();
for(let j=0;j<37;j++) { const f=pending; pending=null; f(); }
assert.equal(elems.time.textContent, "Block 37 / 37");
for (const [url, expected] of [["#natural-33","An isolated warning"], ["#hold-27","Quiet relative to the current reference"],["#pair-27","Second alarm confirmed"]]) {
    env.location.hash=url; env.fromLink(); assert.equal(elems.state.textContent, expected);
}
console.log("Passed 114 block renders, autoplay, language toggle and block links.");
