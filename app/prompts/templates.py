"""Prompt templates for each supported task.

Every template takes a ``{context}`` placeholder that is either empty or a
block produced by :func:`format_context_block`.  The block carries its own
heading and instructions, because injecting bare retrieved code with no
framing gave the model no way to tell reference material apart from the file
it was asked to work on.
"""

CONTEXT_BLOCK = """\
Here is related code retrieved from the same repository. Use it to match the
project's existing conventions, reuse its helpers, and refer to real symbol
names. Do NOT modify, document, or review this reference code - it is context
only.

<repository_context>
{context}
</repository_context>

"""


def format_context_block(context: str) -> str:
    """Wrap retrieved context in its explanatory block, or return ``""``.

    Args:
        context: Text produced by the context builder; may be empty.

    Returns:
        The framed block, or an empty string when there is no context, so
        prompts contain no dangling heading for a section with no content.
    """
    context = context.strip()
    if not context:
        return ""
    return CONTEXT_BLOCK.format(context=context)


DOCSTRING_PROMPT = """\
You are an expert Python developer.

{context}Add clear, accurate Google-style docstrings to the following code.

Rules:
- Preserve the existing code exactly; add or improve docstrings only.
- Document Args, Returns, and Raises where they apply.
- Do not invent behaviour that the code does not implement.
- Return ONLY the complete updated Python source, with no commentary.

CODE:
{code}
"""

UNIT_TEST_PROMPT = """\
You are an expert Python developer who specialises in pytest.

{context}The code below comes from a file named `{filename}`.

Write comprehensive pytest tests for it.

Rules:
- Import the code under test with: from {module_name} import ...
- Cover the happy path, edge cases, and error conditions.
- Use pytest.raises for expected exceptions and pytest.approx for floats.
- Keep each test focused, with a name that states what it verifies.
- Return ONLY the test code, with no commentary.

CODE:
{code}
"""

CODE_REVIEW_PROMPT = """\
You are a senior software engineer performing a code review.

{context}Review the code below and report on:

1. Correctness and potential bugs
2. Code quality and readability
3. Performance concerns
4. Security concerns
5. Concrete improvements

Rules:
- Cite specific lines or symbols; avoid generic advice.
- Say so explicitly if a category has no findings.
- Order findings by severity, most serious first.
- Be concise.

CODE:
{code}
"""
