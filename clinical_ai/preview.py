"""Offline, script-free report for the built-in synthetic example."""
from html import escape


def _text(value):
    return escape(str(value).replace("_", " "))


def _list(values):
    return " · ".join(map(_text, values))


def render(trace):
    """Render only the synthetic trace produced by clinical_ai.demo.run()."""
    train = trace["training"]
    selection = trace["selection"]
    review = trace["review"]
    now = trace["after_revocation"]
    fields = "".join(f"<div><b>{_text(k)}</b>{_text(v)}</div>" for k, v in trace["query"].items())
    rows = []
    for item in trace["claims"]:
        role = "Supporting observation" if item["role"] == "support" else "Contrary observation"
        rows.append(f'<li><b>{_text(item["source"])}</b><span>{role}</span>'
                    f'<em>{_text(item["state"])}</em></li>')
    for group, text in [("match_only", "No fields for release"), ("no_match", "Matching denied"),
                        ("expired", "Grant expired")]:
        rows.append(f'<li class="off"><b>{_list(selection[group])}</b><span>{text}</span>'
                    '<em>withheld</em></li>')
    tabs, choices, pages = [], [], []
    for i, (key, item) in enumerate(trace["conditions"].items()):
        tag = "case" + str(i)
        tabs.append(f'<input name="condition" type="radio" id="{tag}" '
                    f'{"checked" if i == 3 else ""}>')
        choices.append(f'<label for="{tag}">{_text(key)}</label>')
        cited = _list(item["citations"])
        pages.append(f'<section class="{tag}"><h3>{_text(item["input"])}</h3>'
                     f'<p>{"Evidence from " + cited if cited else "No evidence supplied"}</p>'
                     f'<div class="count">{len(item["citations"])} / 2 fragments</div></section>')
    checks = [(selection["hidden_edit_unchanged"], "Hidden field changed", "Ranking and visible output unchanged"),
              (now["cached_source_denied"], "Source S1 revoked", "Old citation blocked. New query returns " +
               _list(now["fresh_citations"])),
              (trace["private_adapter_absent_and_blocked"], "Private adapter absent",
               "Request denied. No plaintext fallback")]
    badges = "".join(f'<article><b>{"PASS" if ok else "FAIL"}</b> {_text(title)}'
                     f'<p>{msg if ok else "Unexpected result"}</p></article>'
                     for ok, title, msg in checks)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>MPPC | Synthetic evidence trace</title><style>{_CSS}</style></head>
<body><main>
<header><strong>MPPC &nbsp; / &nbsp; METHODS</strong><span>OFFLINE &nbsp; • &nbsp; SYNTHETIC</span></header>
<h1>Which evidence reaches the reader?</h1>
<p class="intro">One sparse query across {train['simulated_sites']} simulated sites. The same finding can
support or challenge a hypothesis. The source controls which fields leave the site.</p>
<div class="strip">{fields}</div>
<div class="grid">
<div class="box"><div class="small">01 &nbsp; FIELD DISCLOSURE</div>
<h2>{selection['delivered']} fragments reach the reader</h2><ul>{''.join(rows)}</ul>
<details><summary>Inspect the selection rule</summary>
<p>The local simulation shortlists up to {selection['candidate_limit']} eligible, visible candidates.
Only <b>{_list(selection['fields'])}</b> and its authorised location are available for
review. The measurement, its raw string and a second finding remain local.
Roles are supplied by the example.</p></details></div>
<div class="box"><div class="small">02 &nbsp; PAIRED INPUTS</div>
<h2>Compare the four inputs</h2>
<fieldset><legend>Choose an input condition</legend>{''.join(tabs)}
<div class="choices">{''.join(choices)}</div>{''.join(pages)}</fieldset>
<p class="muted">C0 and C1 use the current case alone. C2 and C3 add the same authorised evidence.
The callback records its inputs and returns a symbolic label.</p></div>
</div>
<div class="box"><div class="small">03 &nbsp; EVIDENCE-FIRST REVIEW</div>
<div class="steps"><div><span>Initial assessment</span><b>{_list(review['initial'])}</b></div>
<div><span>Statements checked</span><b>{review['checked']}</b></div>
<div><span>System output revealed</span><b>{_list(review['system'])}</b></div>
<div><span>Signed reference</span><b>{_list(review['signed'])}</b></div></div>
<p class="muted">After disagreement, {review['reviewers']} reviewers contribute to the final decision.
The initial assessment remains on record. X and Y are arbitrary symbols.</p></div>
<div class="checks">{badges}</div>
<footer>Local plaintext reference &nbsp;·&nbsp; {train['epochs']} training epoch &nbsp;·&nbsp;
Seed {train['seed']} &nbsp;·&nbsp; No patient records, clinical predictions or protected runtime execution</footer>
</main></body></html>"""


_CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f1f5f8;color:#182c43;font:16px/1.5 Arial,sans-serif}
main{max-width:1080px;margin:auto;padding:30px 32px}
header,li,.strip,.steps,.checks,.choices{display:flex;align-items:center;justify-content:space-between;gap:12px}
header,.small,article b{font-size:12px;letter-spacing:1.4px;font-weight:700}
header{border-bottom:1px solid #c8d6e0;padding-bottom:16px}
header span,article b{color:#006856}
h1{font-size:clamp(28px,4.1vw,44px);letter-spacing:-1.4px;line-height:1.14;margin:28px 0 10px}
.intro{max-width:820px;margin:0;color:#415a73;font-size:17px}
.strip{margin:22px 0 16px;background:#142e4a;color:#d7edf7;padding:15px 23px;border-radius:12px;flex-wrap:wrap}
.strip div{font-size:14px}.strip b{color:white;margin-right:11px;text-transform:capitalize}
.grid{display:grid;grid-template-columns:1.25fr 1fr;gap:16px;margin-bottom:16px}
.box{background:white;border-radius:13px;border:1px solid #dce5ec;padding:22px}
.small{color:#245da6}h2,h3{font-size:21px;letter-spacing:-.5px;line-height:1.25;margin:7px 0 14px}
ul{list-style:none;padding:0;margin:0}li{font-size:15px;border-top:1px solid #e1e9ef;padding:9px 0}
li b{color:#00725f}li:nth-child(2) b{color:#7047a7}li span{flex:1}li em{font-style:normal;font-size:14px}
.off,.off b,footer,.muted,.steps span,legend{color:#53687b}
summary{font-size:14px;font-weight:bold;color:#215caa;cursor:pointer}details{margin-top:10px}
details p,.muted,article p{font-size:14px;margin:10px 0 0}fieldset{min-width:0;padding:0;margin:0;border:0}
legend{font-size:14px;padding:0;margin-bottom:7px}input{position:absolute;opacity:0;width:1px;height:1px}
.choices{gap:6px}label{flex:1;cursor:pointer;font-weight:700;border-radius:8px;padding:8px;text-align:center;background:#edf3f9}
#case0:checked~.choices [for=case0],#case1:checked~.choices [for=case1],
#case2:checked~.choices [for=case2],#case3:checked~.choices [for=case3]{background:#245da6;color:white}
input:focus-visible~.choices{outline:2px solid #845ec2;outline-offset:3px}
section{display:none;margin:10px 0 3px;background:#f1f6fb;border-radius:10px;padding:16px}
#case0:checked~.case0,#case1:checked~.case1,#case2:checked~.case2,#case3:checked~.case3{display:block}
h3,section p{margin:0 0 4px}.count{font-size:14px;margin-top:10px;color:#215caa;font-weight:bold}
.steps{margin-top:14px;align-items:stretch;flex-wrap:wrap}
.steps div{flex:1;border-left:3px solid #0089ba;padding-left:12px;min-width:145px}
.steps div:last-child{border-color:#008f7a}.steps span{font-size:14px;display:block}
.steps b{font-size:23px}.checks{margin:16px 0;align-items:stretch;flex-wrap:wrap}
article{font-size:14px;flex:1;min-width:200px;border-top:2px solid #008f7a;padding:13px 4px 0}
article b{margin-right:4px;font-size:11px}article p{margin-top:5px;color:#455c6d}footer{font-size:13px}
@media(max-width:780px){.grid{grid-template-columns:1fr}main{padding:20px 14px}.box{padding:16px}
.strip{display:grid}li,li em{font-size:13px}header{font-size:10px}.steps div{min-width:125px}}
@media print{main{padding:0}.box,article{break-inside:avoid}.choices,legend{display:none}
section{display:block;margin:3px;padding:4px}h3,section p,.count{display:inline;font-size:12px}}
"""
