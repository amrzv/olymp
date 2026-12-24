import unittest
from pathlib import Path

from format_markdown import format_text


class DescriptionMathTests(unittest.TestCase):
    def format(self, text):
        result = format_text(Path("test.md"), text, split_commas=True)
        self.assertEqual(result.issues, [])
        self.assertEqual(format_text(Path("test.md"), result.text, split_commas=True).text, result.text)
        return result.text

    def test_description_display_becomes_inline_before_next_heading(self):
        before = "# 1\nSimplify:\n$$\n\\frac{a^{\\sqrt{2}}}{a^{2}}.\n$$\n# 2\nNext.\n"
        after = "# 1\nSimplify:\n$\\frac{a^{\\sqrt{2}}}{a^{2}}$.\n\n# 2\nNext.\n"
        self.assertEqual(self.format(before), after)

    def test_same_line_display_becomes_inline(self):
        self.assertEqual(self.format("Before $$x^2$$ after.\n"), "Before $x^2$ after.\n")

    def test_multiline_description_formula_is_joined(self):
        before = "# 1\n$$\n  x^2 +\n  y^2 = 1\n$$\n"
        self.assertEqual(self.format(before), "# 1\n$x^2 + y^2 = 1$\n")

    def test_multiline_latex_environment_keeps_its_row_separators(self):
        before = "$$\n\\begin{cases}\nx=1 \\\\\ny=2\n\\end{cases}\n$$\n"
        after = "$\\begin{cases} x=1 \\\\ y=2 \\end{cases}$\n"
        self.assertEqual(self.format(before), after)

    def test_adjacent_displays(self):
        self.assertEqual(self.format("$$x$$$$y$$"), "$x$ $y$\n")

    def test_answer_and_solution_displays_are_preserved(self):
        for summary in ("Answer", "Solution"):
            with self.subTest(summary=summary):
                before = f"<details><summary>{summary}</summary>\n$$\nx^2\n$$\n</details>"
                after = f"<details><summary>{summary}</summary>\n\n$$\nx^2\n$$\n</details>\n"
                self.assertEqual(self.format(before), after)

    def test_nested_details_and_following_problem(self):
        before = "# 1\n$$x$$\n" "<details><summary>Answer</summary>\n\n$$a$$\n" "<details><summary>Solution</summary>\n\n$$b$$\n</details>\n" "$$c$$\n</details>\n\n# 2\n$$y$$\n"
        self.assertEqual(self.format(before), before.replace("$$x$$", "$x$").replace("$$y$$", "$y$"))

    def test_details_state_survives_code_and_math_fences(self):
        before = "<details><summary>Solution</summary>\n\n$$a$$\n" "```html\n</details>\n$$example$$\n```\n" "$$b$$\n```math\nx^2\n```\n$$c$$\n</details>\n" "\n~~~html\n<details>\n~~~\n$$d$$\n"
        self.assertEqual(self.format(before), before.replace("$$d$$", "$d$"))

    def test_details_tag_case_and_attributes(self):
        before = '<DETAILS open title="a > b">$$x$$</DETAILS> $$y$$\n'
        self.assertEqual(self.format(before), before.replace("$$y$$", "$y$"))

    def test_inline_code_does_not_change_details_state(self):
        before = "Use `<details>` with $$x$$ and `</details>`.\n"
        self.assertEqual(self.format(before), before.replace("$$x$$", "$x$"))

    def test_code_examples_and_inline_math_are_preserved(self):
        before = "Use `$$x$$`, ``a ` $$y$$``, or $z^2$.\n\n```text\n$$not math$$\n```\n"
        self.assertEqual(self.format(before), before)

    def test_existing_math_fences_are_preserved(self):
        before = "Formula:\n```math\n\\frac{1}{2}\n```\n"
        self.assertEqual(self.format(before), before)

    def test_escaped_dollars_are_preserved(self):
        before = r"\$\$literal\$\$ and $$\text{\$\$}$$."
        after = r"\$\$literal\$\$ and $\text{\$\$}$." + "\n"
        self.assertEqual(self.format(before), after)

    def test_no_split_commas_option_applies_to_converted_math(self):
        before = "$$x+1, y+2$$\n"
        self.assertEqual(self.format(before), "$x+1$, $y+2$\n")
        result = format_text(Path("test.md"), before, split_commas=False)
        self.assertEqual(result.issues, [])
        self.assertEqual(result.text, "$x+1, y+2$\n")

    def test_unclosed_display_is_reported_without_inventing_a_closer(self):
        before = "Formula:\n$$\nx^2\n"
        result = format_text(Path("test.md"), before, split_commas=True)
        self.assertEqual(result.text, before)
        self.assertIn("unclosed display math block", [issue.message for issue in result.issues])


class HeadingSpacingTests(unittest.TestCase):
    def format(self, text):
        result = format_text(Path("test.md"), text, split_commas=True)
        self.assertEqual(result.issues, [])
        self.assertEqual(format_text(Path("test.md"), result.text, split_commas=True).text, result.text)
        return result.text

    def test_consecutive_headings_stay_adjacent(self):
        before = "# \u041f\u0435\u0440\u0448\u0438\u0439 \u0434\u0435\u043d\u044c\n## 1\n"
        self.assertEqual(self.format(before), before)

    def test_blank_line_between_consecutive_headings_is_removed(self):
        before = "# I \u0442\u0443\u0440\n\n## 1\n"
        self.assertEqual(self.format(before), before.replace("\n\n", "\n"))

    def test_heading_chain_with_multiple_blank_lines(self):
        before = "# Day one\n\n## Round one\n\n\n### 1\n\nProblem text.\n"
        after = "# Day one\n## Round one\n### 1\nProblem text.\n"
        self.assertEqual(self.format(before), after)

    def test_all_heading_levels_and_empty_headings(self):
        before = "###### Six\n\n##### Five\n\n#### Four\n\n### Three\n\n## Two\n\n#\n"
        self.assertEqual(self.format(before), before.replace("\n\n", "\n"))

    def test_problem_after_body_text_keeps_blank_line(self):
        for separator in ("\n", "\n\n"):
            with self.subTest(separator=separator):
                before = f"# Day one\n## 1\nFirst problem.{separator}## 2\nSecond problem.\n"
                after = "# Day one\n## 1\nFirst problem.\n\n## 2\nSecond problem.\n"
                self.assertEqual(self.format(before), after)

    def test_fenced_heading_example_keeps_its_blank_line(self):
        before = "```markdown\n# Round one\n\n## 1\n```\n"
        self.assertEqual(self.format(before), before)

    def test_indented_headings(self):
        before = " # Round one\n\n   ## Problem one\n"
        self.assertEqual(self.format(before), before.replace("\n\n", "\n"))

    def test_hash_text_is_not_a_heading(self):
        for line in ("Not a # heading", "#hashtag", "####### Too many hashes", "    # Indented code"):
            with self.subTest(line=line):
                before = f"{line}\n\n## 1\n"
                self.assertEqual(self.format(before), before)

    def test_crlf_heading_gap(self):
        before = "# Round one\r\n\r\n## 1\r\n"
        self.assertEqual(self.format(before), "# Round one\n## 1\n")


if __name__ == "__main__":
    unittest.main()
