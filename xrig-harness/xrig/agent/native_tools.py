"""Built-in tools exposed to the model.

Registered by ``register_default_tools`` based on settings:
  - get_current_time   : deterministic clock
  - recall_memory      : search the Graphiti temporal graph        (if memory on)
  - remember_fact      : write a durable fact to memory            (if memory on)
  - list_files/read_file : sandboxed to the workspace dir
  - web_fetch/web_search : network (if tools.web_enabled)
  - run_shell          : argv-allowlisted, no shell injection      (if tools.shell_enabled)
"""

from __future__ import annotations

import ast
import asyncio
import datetime as _dt
import math
import operator
import shlex
from pathlib import Path

from xrig.agent.context_vars import current_session
from xrig.agent.tools import ToolRegistry
from xrig.config import Settings, ToolSettings, get_settings
from xrig.types import ToolSpec


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n… [truncated, {len(text) - limit} more chars]"


# Many sites (Wikipedia, news, etc.) 403 non-browser User-Agents, so present as a
# normal browser for all outbound fetches/searches.
_BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


# --------------------------------------------------------------------- calculator
# A safe arithmetic evaluator: parse to an AST and walk only a whitelist of nodes,
# names, and functions — so no arbitrary code can run (unlike eval()).
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf}
_FUNCS = {
    name: getattr(math, name)
    for name in (
        "sqrt", "cbrt", "exp", "expm1", "log2", "log10", "log1p",
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "degrees", "radians", "factorial", "gcd", "lcm",
        "floor", "ceil", "trunc", "fabs", "hypot", "copysign", "fmod",
        "comb", "perm", "isqrt",
    )
    if hasattr(math, name)
}
# Friendlier aliases: ln = natural log, log = base-10 by default (log(x, b) for base b).
_FUNCS["ln"] = math.log
_FUNCS["log"] = lambda x, base=10.0: math.log(x, base)
_FUNCS["abs"] = abs
_FUNCS["round"] = round
_FUNCS["min"] = min
_FUNCS["max"] = max


def _safe_eval(expr: str) -> float:
    def ev(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("only numeric literals are allowed")
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name):
            if node.id in _CONSTS:
                return _CONSTS[node.id]
            raise ValueError(f"unknown name: {node.id!r}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
                raise ValueError("unknown or disallowed function")
            if node.keywords:
                raise ValueError("keyword arguments are not supported")
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError("unsupported expression")

    return ev(ast.parse(expr, mode="eval").body)


def register_default_tools(
    registry: ToolRegistry, memory=None, settings: Settings | None = None, runtime=None
) -> None:
    settings = settings or get_settings()
    ts: ToolSettings = settings.tools

    # ------------------------------------------------------------ clock
    async def get_current_time(args: dict) -> str:
        tz = args.get("timezone", "UTC")
        now = _dt.datetime.now(_dt.timezone.utc)
        return f"The current time is {now:%Y-%m-%d %H:%M:%S} UTC (requested tz: {tz})."

    registry.register(
        ToolSpec(
            name="get_current_time",
            description="Get the current date and time. Call this whenever the user "
            "asks what time or date it is.",
            parameters={
                "type": "object",
                "properties": {
                    "timezone": {"type": "string", "description": "IANA timezone."}
                },
            },
        ),
        get_current_time,
    )

    # ------------------------------------------------------------ calculator
    async def calculator(args: dict) -> str:
        expr = (args.get("expression") or "").strip()
        if not expr:
            return "error: empty expression"
        try:
            result = _safe_eval(expr)
        except ZeroDivisionError:
            return "error: division by zero"
        except Exception as exc:  # malformed/disallowed expression
            return f"error: could not evaluate {expr!r}: {exc}"
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return f"{expr} = {result}"

    registry.register(
        ToolSpec(
            name="calculator",
            description=(
                "Evaluate a math expression and return the exact result. ALWAYS use "
                "this for any arithmetic instead of computing in your head. Supports "
                "+ - * / // % ** and parentheses, the constants pi/e/tau, and functions "
                "like sqrt, cbrt, exp, ln, log (base-10; log(x,b) for base b), log2, "
                "log10, sin, cos, tan, asin/acos/atan, degrees, radians, factorial, "
                "gcd, floor, ceil, abs, round, min, max, hypot, comb, perm."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The expression, e.g. '(800 - 600) / 2' or 'sqrt(2)*pi'.",
                    }
                },
                "required": ["expression"],
            },
        ),
        calculator,
    )

    # ------------------------------------------------------------ memory
    if memory is not None:
        async def recall_memory(args: dict) -> str:
            out = await memory.recall(current_session.get(), args.get("query", ""))
            return out or "No relevant memory found."

        registry.register(
            ToolSpec(
                name="recall_memory",
                description="Search the agent's long-term temporal memory for facts "
                "about the user or past conversation.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "What to look up."}},
                    "required": ["query"],
                },
            ),
            recall_memory,
        )

        async def remember_fact(args: dict) -> str:
            fact = (args.get("fact") or "").strip()
            if not fact:
                return "error: empty fact"
            await memory.remember(current_session.get(), fact)
            return f"Stored: {fact}"

        registry.register(
            ToolSpec(
                name="remember_fact",
                description="Store an important fact about the user durably in memory "
                "so it can be recalled in future conversations.",
                parameters={
                    "type": "object",
                    "properties": {"fact": {"type": "string", "description": "The fact to store."}},
                    "required": ["fact"],
                },
            ),
            remember_fact,
        )

    # ------------------------------------------------------------ knowledge graph
    if runtime is not None and memory is not None:
        async def search_knowledge(args: dict) -> str:
            slug = runtime.active_kg.get(current_session.get())
            if not slug:
                return "No knowledge graph is selected. The user can pick one with /knowledge."
            out = await runtime.knowledge.recall(slug, args.get("query", ""))
            return out or "No relevant information found in the selected knowledge graph."

        registry.register(
            ToolSpec(
                name="search_knowledge",
                description="Search the currently-selected knowledge graph (built from "
                "the user's uploaded file) for relevant facts. Use this to answer "
                "questions about the document the user is chatting with.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "What to look up."}},
                    "required": ["query"],
                },
            ),
            search_knowledge,
        )

    # ------------------------------------------------------------ filesystem (sandboxed)
    workspace = settings.workspace_dir.resolve()

    def _resolve(rel: str) -> Path | None:
        """Resolve a path inside the workspace; None if it escapes the sandbox."""
        target = (workspace / rel).resolve()
        if target == workspace or workspace in target.parents:
            return target
        return None

    async def list_files(args: dict) -> str:
        target = _resolve(args.get("path", "."))
        if target is None:
            return "error: path is outside the workspace sandbox"
        if not target.exists():
            return f"error: not found: {args.get('path', '.')}"
        if target.is_file():
            return target.name
        entries = []
        for p in sorted(target.iterdir()):
            kind = "dir" if p.is_dir() else "file"
            size = p.stat().st_size if p.is_file() else ""
            entries.append(f"[{kind}] {p.relative_to(workspace)} {size}")
        return "\n".join(entries) or "(empty)"

    registry.register(
        ToolSpec(
            name="list_files",
            description=f"List files/directories within the agent workspace ({workspace}).",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative path; default '.'"}},
            },
        ),
        list_files,
    )

    async def read_file(args: dict) -> str:
        rel = args.get("path", "")
        target = _resolve(rel)
        if target is None:
            return "error: path is outside the workspace sandbox"
        if not target.is_file():
            return f"error: not a file: {rel}"
        try:
            data = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"error: {exc}"
        return _truncate(data, ts.max_output_chars)

    registry.register(
        ToolSpec(
            name="read_file",
            description=f"Read a UTF-8 text file from the workspace ({workspace}).",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative file path."}},
                "required": ["path"],
            },
        ),
        read_file,
    )

    # ------------------------------------------------------------ web
    if ts.web_enabled:
        import httpx

        async def web_fetch(args: dict) -> str:
            url = (args.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                return "error: url must start with http:// or https://"
            try:
                async with httpx.AsyncClient(timeout=ts.web_timeout_s, follow_redirects=True) as c:
                    r = await c.get(
                        url,
                        headers={
                            "User-Agent": _BROWSER_UA,
                            "Accept": "text/html,application/xhtml+xml,*/*",
                        },
                    )
            except httpx.HTTPError as exc:
                return f"error: fetch failed: {exc}"
            body = r.text
            if "html" in r.headers.get("content-type", "") or body.lstrip().startswith("<"):
                body = _strip_html(body)
            return _truncate(f"[{r.status_code}] {url}\n\n{body}", ts.max_output_chars)

        registry.register(
            ToolSpec(
                name="web_fetch",
                description="Fetch a web page by URL and return its text content.",
                parameters={
                    "type": "object",
                    "properties": {"url": {"type": "string", "description": "Absolute http(s) URL."}},
                    "required": ["url"],
                },
            ),
            web_fetch,
        )

        async def web_search(args: dict) -> str:
            q = (args.get("query") or "").strip()
            if not q:
                return "error: empty query"
            results = await _ddg_html_search(q, ts.web_timeout_s)
            if results:
                return _truncate(
                    "\n\n".join(
                        f"{i}. {r['title']}\n   {r['url']}\n   {r['snippet']}"
                        for i, r in enumerate(results, 1)
                    ),
                    ts.max_output_chars,
                )
            # fall back to the instant-answer API for encyclopedic queries
            try:
                async with httpx.AsyncClient(timeout=ts.web_timeout_s) as c:
                    r = await c.get(
                        "https://api.duckduckgo.com/",
                        params={"q": q, "format": "json", "no_html": "1"},
                        headers={"User-Agent": _BROWSER_UA},
                    )
                data = r.json()
            except (httpx.HTTPError, ValueError) as exc:
                return f"error: search failed: {exc}"
            if data.get("AbstractText"):
                return f"{data['AbstractText']} ({data.get('AbstractURL', '')})"
            return f"No results for {q!r}."

        registry.register(
            ToolSpec(
                name="web_search",
                description="Search the web (DuckDuckGo) and return summary results.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "Search query."}},
                    "required": ["query"],
                },
            ),
            web_search,
        )

    # ------------------------------------------------------------ shell (gated)
    if ts.shell_enabled:
        allow = set(ts.shell_allowlist)

        async def run_shell(args: dict) -> str:
            cmd = (args.get("command") or "").strip()
            if not cmd:
                return "error: empty command"
            try:
                argv = shlex.split(cmd)
            except ValueError as exc:
                return f"error: cannot parse command: {exc}"
            if not argv:
                return "error: empty command"
            if Path(argv[0]).name not in allow:
                return (
                    f"error: '{argv[0]}' is not allow-listed. "
                    f"Allowed: {', '.join(sorted(allow))}"
                )
            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    cwd=str(workspace),
                )
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=ts.shell_timeout_s)
            except asyncio.TimeoutError:
                return f"error: command timed out after {ts.shell_timeout_s}s"
            except OSError as exc:
                return f"error: {exc}"
            text = out.decode("utf-8", "replace")
            return _truncate(f"$ {cmd}\n{text}", ts.max_output_chars)

        registry.register(
            ToolSpec(
                name="run_shell",
                description="Run an allow-listed shell command (no pipes/redirects) in "
                "the workspace and return its output.",
                parameters={
                    "type": "object",
                    "properties": {"command": {"type": "string", "description": "The command."}},
                    "required": ["command"],
                },
            ),
            run_shell,
        )


def _strip_html(html: str) -> str:
    import re

    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = re.sub(r"&[a-z]+;", " ", text)
    return re.sub(r"\s+", " ", text).strip()


async def _ddg_html_search(query: str, timeout: float, limit: int = 6) -> list[dict]:
    """Real web results via DuckDuckGo's keyless HTML endpoint."""
    import html as _html
    import re
    from urllib.parse import parse_qs, unquote, urlparse

    import httpx

    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as c:
            r = await c.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query},
                headers={"User-Agent": _BROWSER_UA},
            )
        body = r.text
    except httpx.HTTPError:
        return []

    links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', body, re.S)
    snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', body, re.S)

    def clean(s: str) -> str:
        return _html.unescape(re.sub(r"<[^>]+>", "", s)).strip()

    def real_url(href: str) -> str:
        if href.startswith("//"):
            href = "https:" + href
        if "duckduckgo.com/l/" in href or "uddg=" in href:
            qs = parse_qs(urlparse(href).query)
            if "uddg" in qs:
                return unquote(qs["uddg"][0])
        return href

    out: list[dict] = []
    for (href, title), snip in zip(links, snips):
        out.append({"title": clean(title), "url": real_url(href), "snippet": clean(snip)})
        if len(out) >= limit:
            break
    return out
