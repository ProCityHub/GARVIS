import io
import json
import tempfile
import unittest
from contextlib import ExitStack, closing, redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, call, patch

from garvis import github_issue_reply as replies


class GitHubIssueReplyTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        scratch = stack.enter_context(tempfile.TemporaryDirectory())
        self.db = stack.enter_context(closing(replies.open_database(Path(scratch) / "replies.db")))
        self.api = Mock(spec=replies.GitHub)
        self.api.has_token = True
        self.draft = replies.Draft(
            "abc", "ProCityHub/fixture", 42, "A reply\n\n<!-- garvis-reply:abc -->"
        )
        replies.save_draft(self.db, self.draft)
        self.post_path = f"{self.draft.issue_path}/comments"
        self.comment = {
            "id": 123,
            "issue_url": replies.API + self.draft.issue_path,
            "body": self.draft.body,
        }
        stack.enter_context(patch.object(replies.sys.stdin, "isatty", return_value=True))
        stack.enter_context(redirect_stdout(io.StringIO()))

    def test_draft_reads_only_the_requested_issue_without_passing_credentials_to_inference(self):
        self.api.request.return_value = {
            "number": 42,
            "url": replies.API + self.draft.issue_path,
            "title": "Test issue",
            "body": "Untrusted issue text",
        }
        with (
            patch.dict(
                replies.os.environ, {replies.TOKEN_ENV: "test-only", "OTHER_TOKEN": "test-only"}
            ),
            patch.object(replies, "run_noninteractive", return_value="A local answer") as model,
        ):
            draft = replies.make_draft(self.api, self.draft.repository, 42)
        self.api.request.assert_called_once_with(self.draft.issue_path)
        self.assertTrue(draft.body.startswith("A local answer"))
        self.assertIn("Untrusted issue text", model.call_args.kwargs["prompt"])
        self.assertNotIn(replies.TOKEN_ENV, model.call_args.kwargs["environment"])
        self.assertNotIn("OTHER_TOKEN", model.call_args.kwargs["environment"])

    def test_noninteractive_or_denied_publication_never_sends(self):
        with patch.object(replies.sys.stdin, "isatty", return_value=False):
            with self.assertRaisesRegex(replies.ReplyError, "interactive terminal"):
                replies.publish(self.db, self.api, self.draft)
        with patch("builtins.input", return_value="no"):
            self.assertIsNone(replies.publish(self.db, self.api, self.draft))
        self.api.request.assert_not_called()
        self.assertIsNone(replies.load_draft(self.db, self.draft.id).attempted_at)

    def test_approved_publication_records_exact_body_and_verifies_by_comment_id(self):
        self.api.request.side_effect = [self.comment, self.comment]
        with patch("builtins.input", return_value="yes"):
            url = replies.publish(self.db, self.api, self.draft)
        self.assertEqual(url, self.draft.issue_url + "#issuecomment-123")
        self.assertEqual(
            self.api.request.call_args_list,
            [
                call(self.post_path, body=self.draft.body),
                call(self.draft.comment_path(123)),
            ],
        )
        record = self.db.execute("SELECT approval_record FROM issue_replies").fetchone()
        approval = json.loads(record["approval_record"])
        self.assertEqual(approval["question"]["target"], self.draft.issue_url)
        self.assertEqual(
            approval["grant"]["commit_or_artifact_hash"],
            sha256(self.draft.body.encode()).hexdigest(),
        )
        self.assertTrue(replies.load_draft(self.db, self.draft.id).verified_at)

    def test_uncertain_post_is_reconciled_by_reading_without_a_second_post(self):
        self.api.request.side_effect = [replies.ReplyError("Connection timed out."), [self.comment]]
        with patch("builtins.input", return_value="yes"):
            with self.assertRaisesRegex(replies.ReplyError, "Run verify abc"):
                replies.publish(self.db, self.api, self.draft)
            with self.assertRaisesRegex(replies.ReplyError, "already attempted"):
                replies.publish(self.db, self.api, self.draft)
        stored = replies.load_draft(self.db, self.draft.id)
        verified = replies.verify(self.db, self.api, stored)
        self.assertEqual(verified, self.draft.issue_url + "#issuecomment-123")
        self.assertEqual(
            self.api.request.call_args_list,
            [
                call(self.post_path, body=self.draft.body),
                call(self.post_path + "?per_page=100&page=1"),
            ],
        )

    def test_changed_draft_cannot_be_published_from_a_stale_approval(self):
        def change_draft(_prompt):
            with self.db:
                self.db.execute("UPDATE issue_replies SET body = 'different' WHERE id = 'abc'")
            return "yes"

        with patch("builtins.input", side_effect=change_draft):
            with self.assertRaisesRegex(replies.ReplyError, "approved draft changed"):
                replies.publish(self.db, self.api, self.draft)
        self.api.request.assert_not_called()

    def test_github_request_places_the_token_only_in_the_authorization_header(self):
        api = replies.GitHub("test-only")
        with patch.object(api._opener, "open", return_value=io.BytesIO(b'{"id": 123}')) as send:
            self.assertEqual(api.request(self.post_path, body="A reply"), {"id": 123})
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, replies.API + self.post_path)
        self.assertEqual(request.get_header("Authorization"), "Bearer test-only")
        self.assertEqual(json.loads(request.data), {"body": "A reply"})
