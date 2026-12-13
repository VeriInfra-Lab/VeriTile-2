import tempfile
import unittest
from pathlib import Path

import check_workflows

GOOD = """name: x
on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]
  push:
    branches: [main]
concurrency:
  group: ${{ github.workflow }}-${{ github.event.pull_request.number || github.ref }}
  cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}
jobs:
  a:
    if: >-
      github.event_name != 'pull_request' || (github.event.pull_request.draft == false &&
      !startsWith(github.head_ref, 'coordinator/') && !startsWith(github.head_ref, 'agy/') &&
      !startsWith(github.head_ref, 'codex/'))
    runs-on: ubuntu-24.04
  deploy:
    if: github.event_name != 'pull_request' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-24.04
  audit:
    if: github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'
    runs-on: ubuntu-24.04
"""


class CheckWorkflowsTests(unittest.TestCase):
    def errors(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, 'w.yml')
            path.write_text(text)
            return check_workflows.check(path)

    def test_good(self):
        self.assertEqual(self.errors(GOOD), [])

    def test_missing_concurrency(self):
        text = GOOD.replace("concurrency:\n  group: ${{ github.workflow }}-${{ github.event.pull_request.number || github.ref }}\n"
                            "  cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}\n", '')
        self.assertTrue(any('no concurrency' in e for e in self.errors(text)))

    def test_group_not_per_pr(self):
        text = GOOD.replace('github.event.pull_request.number || ', '')
        self.assertTrue(any('keyed per PR' in e for e in self.errors(text)))

    def test_cancel_false(self):
        text = GOOD.replace("${{ github.ref != 'refs/heads/main' }}", 'false')
        self.assertTrue(any('cancel-in-progress' in e for e in self.errors(text)))

    def test_missing_ready_for_review(self):
        text = GOOD.replace(', ready_for_review', '')
        self.assertTrue(any('types' in e for e in self.errors(text)))

    def test_job_without_draft_skip(self):
        text = GOOD.replace('github.event.pull_request.draft == false', 'true')
        self.assertEqual(self.errors(text), ['w.yml job a: does not skip draft PRs'])

    def test_job_without_agent_branch_skip(self):
        text = GOOD.replace(" && !startsWith(github.head_ref, 'agy/')", '')
        self.assertEqual(self.errors(text), ['w.yml job a: does not skip agent-branch PRs'])

    def test_or_with_pull_request_is_not_exempt(self):
        text = GOOD.replace("github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'",
                            "github.event_name == 'schedule' || github.event_name == 'pull_request'")
        self.assertIn('w.yml job audit: does not skip draft PRs', self.errors(text))

    def test_job_level_concurrency(self):
        text = """on:
  issue_comment:
    types: [created]
jobs:
  review:
    if: github.event.issue.draft != true
    concurrency:
      group: r-${{ github.event.issue.number }}
      cancel-in-progress: true
"""
        self.assertEqual(self.errors(text), [])
        self.assertTrue(self.errors(text.replace('    if: github.event.issue.draft != true\n', '')))

    def test_repository_workflows(self):
        self.assertEqual(check_workflows.main([]), 0)


if __name__ == '__main__':
    unittest.main()
