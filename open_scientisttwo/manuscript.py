"""Structured manuscript, native equations/tables, explicit compile recovery receipt."""
import json, re, shutil, subprocess
from pathlib import Path

SECTIONS = [('introduction','Introduction'), ('related_work','Related Work'),
            ('methodology','Methodology'), ('experiments','Experiments'), ('limitations','Limitations')]

_UNICODE_MATH = {
    'α':r'\alpha ','β':r'\beta ','γ':r'\gamma ','δ':r'\delta ','ε':r'\varepsilon ','ϵ':r'\epsilon ','ζ':r'\zeta ',
    'η':r'\eta ','θ':r'\theta ','ϑ':r'\vartheta ','ι':r'\iota ','κ':r'\kappa ','λ':r'\lambda ','μ':r'\mu ',
    'ν':r'\nu ','ξ':r'\xi ','π':r'\pi ','ρ':r'\rho ','σ':r'\sigma ','ς':r'\varsigma ','τ':r'\tau ',
    'υ':r'\upsilon ','φ':r'\varphi ','ϕ':r'\phi ','χ':r'\chi ','ψ':r'\psi ','ω':r'\omega ','ℓ':r'\ell ',
    'Γ':r'\Gamma ','Δ':r'\Delta ','Θ':r'\Theta ','Λ':r'\Lambda ','Ξ':r'\Xi ','Π':r'\Pi ',
    'Σ':r'\Sigma ','Υ':r'\Upsilon ','Φ':r'\Phi ','Ψ':r'\Ψ ','Ω':r'\Omega ',
    '≤':r'\le ','≥':r'\ge ','≠':r'\ne ','≈':r'\approx ','≡':r'\equiv ','≜':r'\triangleq ','∼':r'\sim ','≃':r'\simeq ','≅':r'\cong ','∝':r'\propto ',
    '∈':r'\in ','∉':r'\notin ','∋':r'\ni ','⊂':r'\subset ','⊆':r'\subseteq ','⊃':r'\supset ','⊇':r'\supseteq ','∅':r'\emptyset ',
    '≺':r'\prec ','≻':r'\succ ','≼':r'\preceq ','≽':r'\succeq ','≪':r'\ll ','≫':r'\gg ',
    '∪':r'\cup ','∩':r'\cap ','⊎':r'\uplus ','⊕':r'\oplus ','⊖':r'\ominus ','⊗':r'\otimes ','⊙':r'\odot ','∘':r'\circ ',
    '∀':r'\forall ','∃':r'\exists ','∄':r'\nexists ','∧':r'\land ','∨':r'\lor ','¬':r'\lnot ',
    '→':r'\to ','←':r'\leftarrow ','↔':r'\leftrightarrow ','↦':r'\mapsto ','⟹':r'\implies ','⟺':r'\iff ','⇒':r'\Rightarrow ','⇐':r'\Leftarrow ','⇔':r'\Leftrightarrow ',
    '∞':r'\infty ','∇':r'\nabla ','∂':r'\partial ','∑':r'\sum ','∏':r'\prod ','∫':r'\int ','√':r'\surd ','×':r'\times ','±':r'\pm ','∓':r'\mp ','·':r'\cdot ','÷':r'\div ',
    '‖':r'\| ','∥':r'\| ','⟨':r'\langle ','⟩':r'\rangle ','⌊':r'\lfloor ','⌋':r'\rfloor ','⌈':r'\lceil ','⌉':r'\rceil ',
    'ℝ':r'\mathbb{R} ','ℤ':r'\mathbb{Z} ','ℕ':r'\mathbb{N} ','ℚ':r'\mathbb{Q} ','ℂ':r'\mathbb{C} ','𝔼':r'\mathbb{E} ','ℙ':r'\mathbb{P} ','𝕊':r'\mathbb{S} ',
    '□':r'\square ','■':r'\blacksquare ','∎':r'\square ',
    '⊤':r'\top ','⊥':r'\bot ','ᵀ':r'^{\top} ','⊥':r'\bot ',
    '′':"'",'″':"''",'‴':"'''",'−':'-','–':'--','—':'---','≔':':=','≕':'=:','⁺':'^{+}','⁻':'^{-}','⁎':'^{*}','⋆':r'\star ','†':r'\dagger ',
    '⁰':'^{0}','¹':'^{1}','²':'^{2}','³':'^{3}','⁴':'^{4}','⁵':'^{5}','⁶':'^{6}','⁷':'^{7}','⁸':'^{8}','⁹':'^{9}','ⁿ':'^{n}','ⁱ':'^{i}',
    '₀':'_{0}','₁':'_{1}','₂':'_{2}','₃':'_{3}','₄':'_{4}','₅':'_{5}','₆':'_{6}','₇':'_{7}','₈':'_{8}','₉':'_{9}',
    '₊':'_{+}','₋':'_{-}','₌':'_{=}','ᵢ':'_{i}','ⱼ':'_{j}','ₖ':'_{k}','ₘ':'_{m}','ₙ':'_{n}','ₚ':'_{p}','ᵣ':'_{r}','ₛ':'_{s}','ₜ':'_{t}',
}
_UNICODE_MATH['Ψ'] = r'\Psi '
_UNICODE_ASCII = {k: v.strip().lstrip('\\') for k, v in _UNICODE_MATH.items()}
_UNICODE_ASCII.update({
    '≤':'<=','≥':'>=','≠':'!=','≈':'~=','≡':'==','≜':':=','∼':'~','∝':' prop ',
    '∈':' in ','∉':' not in ','⊂':' subset ','⊆':' subseteq ','⊃':' supset ','⊇':' supseteq ','∅':'{}',
    '∪':' U ','∩':' cap ','⊕':' (+) ','⊗':' (x) ','⊙':' (*) ','∘':' o ',
    '∀':'forall ','∃':'exists ','∧':' and ','∨':' or ','¬':'not ',
    '→':'->','←':'<-','↔':'<->','↦':'|->','⟹':'==>','⟺':'<=>','⇒':'=>','⇐':'<=','⇔':'<=>',
    '×':'x','±':'+-','·':'*','⁺':'+','⁻':'-','ᵀ':'^T','⊤':'^T','⊥':'_perp',
    '‖':'||','∥':'||','⟨':'<','⟩':'>','⌊':'floor(','⌋':')','⌈':'ceil(','⌉':')','′':"'",'″':"''",
})

def _sanitize_math(s):
    return ''.join(_UNICODE_MATH.get(c, c if ord(c) < 128 else '') for c in s)

def _sanitize_verbatim(s):
    return ''.join(_UNICODE_ASCII.get(c, c if ord(c) < 128 else '') for c in s)

def escape(text):
    mapping = {'\\':r'\textbackslash{}','{':r'\{','}':r'\}','&':r'\&','%':r'\%',
               '_':r'\_','#':r'\#','$':r'\$','^':r'\textasciicircum{}','~':r'\textasciitilde{}',
               '\u2013':'--','\u2014':'---','\u2018':'`','\u2019':"'",'\u201c':'``','\u201d':"''",
               '\u00b1':r'$\pm$','\u00d7':r'$\times$'}
    for k, v in _UNICODE_MATH.items():
        if k not in mapping:
            mapping[k] = f'${v.strip()}$'
    return ''.join(mapping.get(c, c if ord(c)<128 else '[U+%04X]' % ord(c)) for c in text)

def _render_inline(text, math=True):
    text = re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)', r'\1', text)
    if not math:
        return escape(text)
    text = re.sub(r'\\\((.*?)\\\)', r'$\1$', text)
    parts = re.split(r'(\$\$[\s\S]*?\$\$|(?<!\$)\$[^$\n]+\$(?!\$))',text)
    out = []
    for p in parts:
        if p.startswith('$') and p.endswith('$'):
            out.append(_sanitize_math(p))
        else:
            esc = escape(p)
            esc = re.sub(r'\*\*([^*]+)\*\*', r'\\textbf{\1}', esc)
            esc = re.sub(r'(?<!\*)\*([^*\n]+)\*(?!\*)', r'\\textit{\1}', esc)
            esc = re.sub(r'`([^`\n]+)`', r'\\texttt{\1}', esc)
            out.append(esc)
    return ''.join(out)

def render(text, math=True):
    if not math:
        return escape(text)
    text = re.sub(r'\\\[([\s\S]*?)\\\]', lambda m: '$$\n' + m.group(1).strip() + '\n$$', text)
    lines = text.splitlines()
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith('## ') and not stripped.startswith('### '):
            i += 1
            continue
        if stripped.startswith('```'):
            out.append(r'\begin{quote}\footnotesize\begin{lstlisting}[breaklines=true,columns=fullflexible,basicstyle=\ttfamily\footnotesize]')
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                out.append(_sanitize_verbatim(lines[i]).replace(r'\end{lstlisting}', 'end_lstlisting'))
                i += 1
            out.append(r'\end{lstlisting}\end{quote}')
            i += 1
            continue
        if stripped.startswith('$$') and (stripped == '$$' or not stripped.endswith('$$')):
            block = [line]
            i += 1
            while i < len(lines):
                block.append(lines[i])
                if lines[i].strip().endswith('$$'):
                    i += 1
                    break
                i += 1
            out.append(_sanitize_math('\n'.join(block)))
            continue
        if stripped.startswith('#### '):
            out.append(r'\subsubsection*{' + _render_inline(stripped[5:].strip(), math) + '}')
            i += 1
            continue
        if stripped.startswith('### '):
            out.append(r'\subsection*{' + _render_inline(stripped[4:].strip(), math) + '}')
            i += 1
            continue
        if stripped.startswith('|') and stripped.endswith('|') and i + 1 < len(lines) and re.match(r'^\s*\|[\s:\-|]+\|\s*$', lines[i+1]):
            headers = [c.strip() for c in stripped.strip('|').split('|')]
            ncols = len(headers)
            col_spec = 'l' + 'r' * max(0, ncols - 1)
            out.append(r'\begin{center}\footnotesize\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{\begin{tabular}{' + col_spec + r'}\toprule')
            out.append(' & '.join(_render_inline(h, math) for h in headers) + r'\\\midrule')
            i += 2
            while i < len(lines):
                rline = lines[i].strip()
                if not (rline.startswith('|') and rline.endswith('|')):
                    break
                cells = [c.strip() for c in rline.strip('|').split('|')]
                if len(cells) < ncols:
                    cells += [''] * (ncols - len(cells))
                elif len(cells) > ncols:
                    cells = cells[:ncols]
                out.append(' & '.join(_render_inline(c, math) for c in cells) + r'\\')
                i += 1
            out.append(r'\bottomrule\end{tabular}}\end{center}')
            continue
        out.append(_render_inline(line, math))
        i += 1
    return '\n'.join(out)

_SECTION_ALIASES = {
    'related_work': ('prior_work', 'background', 'literature_review'),
    'methodology': ('methods', 'proposed_method', 'approach'),
    'experiments': ('empirical_evaluation', 'experimental_evaluation', 'experimental_results', 'results', 'evaluation'),
    'limitations': ('limitations_and_conclusion', 'discussion_and_limitations', 'discussion'),
}


def _normalize_sections(response):
    out = dict(response)
    for canonical, aliases in _SECTION_ALIASES.items():
        if not (isinstance(out.get(canonical), str) and out[canonical].strip()):
            for alt in aliases:
                if isinstance(out.get(alt), str) and out[alt].strip():
                    out[canonical] = out[alt]
                    break
    return out


def write_manuscript(root, response, claims, refs, spec):
    root=Path(root)
    # Compatibility for old injected Writer fixtures; live prompts require all fields.
    if 'method' in response and 'methodology' not in response and 'introduction' not in response:
        response = dict(title=spec['title'], abstract='Measured research report.', introduction='Benchmark and baseline analysis.',
                        related_work='See verified references.', methodology=response['method'], experiments='Measured results follow.',
                        limitations=response['limitations'])
    response = _normalize_sections(response)
    for key in ['title','abstract']+[x[0] for x in SECTIONS]:
        if not isinstance(response.get(key),str) or not response[key].strip():
            raise ValueError('Writer missing '+key)
        if key != 'title':
            cleaned = re.split(r'(?m)^#{1,3}\s*(?:References|Appendix\b).*$', response[key])[0].strip()
            if cleaned:
                response[key] = cleaned
    (root/'manuscript_sections.json').write_text(json.dumps(response,indent=2))
    rows='\n'.join(f"| {c['label']} | {c.get('value',c.get('mse')):.9f} |" for c in claims)
    text='# '+response['title']+'\n\n## Abstract\n'+response['abstract']+'\n'
    for key,title in SECTIONS:
        text+='\n## '+title+'\n'+response[key]+'\n'
    text+='\n## References\n'+'\n'.join(f"- {r['title']}. DOI: {r['doi']}" for r in refs)+'\n'
    text+=f"\n## Appendix A: Complete Experimental Trajectory Manifest\n\n| Experiment | {spec['primary_metric']} |\n|---|---|\n"+rows+'\n'
    (root/'manuscript.md').write_text(text)
    compiler=shutil.which('pdflatex')
    if not compiler:
        raise RuntimeError('pdflatex required to produce manuscript.pdf')
    receipt={}
    for native in (True,False):
        latex=r'''\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb,booktabs,longtable,graphicx,geometry,hyperref,listings}
\geometry{margin=25mm}
\hypersetup{colorlinks=true,urlcolor=blue}
\setlength{\parskip}{6pt}
\begin{document}
'''
        latex+='\\title{'+escape(response['title'])+'}\n\\author{Anonymous Authors}\n\\date{}\\maketitle\n'
        latex+='\\begin{abstract}\n'+render(response['abstract'],native)+'\n\\end{abstract}\n'
        for key,title in SECTIONS:
            latex+='\\section{'+title+'}\n'+render(response[key],native)+'\n'
        ref_lines = []
        for idx, r in enumerate(refs, 1):
            auth = r.get('authors', '').strip()
            yr = r.get('year', '').strip()
            prefix = f'[{idx}] ' + (f'{escape(auth)} ({escape(yr)}). ' if auth and yr else (f'{escape(auth)}. ' if auth else ''))
            ref_lines.append(prefix + escape(r['title']) + '. DOI: ' + escape(r['doi']))
        latex+='\\section*{References}\n'+'\n\n'.join(ref_lines)+'\n'
        latex+='\\end{document}\n'
        (root/'manuscript.tex').write_text(latex)
        results=[]
        for _ in range(2):
            r=subprocess.run([compiler,'-no-shell-escape','-interaction=nonstopmode','-halt-on-error','manuscript.tex'],cwd=root,capture_output=True,text=True,timeout=60)
            results.append(r.returncode)
            if r.returncode:break
        receipt.update(native_math=native, returncodes=results, fallback=not native)
        if r.returncode==0:
            (root/'pdf_build.json').write_text(json.dumps(receipt,indent=2));return
        (root/('latex_native_failure.log' if native else 'latex_safe_failure.log')).write_text(r.stdout)
    (root/'pdf_build.json').write_text(json.dumps(receipt,indent=2))
    raise RuntimeError('PDF compilation failed; inspect latex_safe_failure.log')
