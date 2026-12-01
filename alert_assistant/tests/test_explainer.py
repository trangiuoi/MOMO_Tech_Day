import json
import unittest
import tempfile
from urllib.error import HTTPError
from pathlib import Path
from unittest.mock import call, patch

import pandas as pd

from alert_assistant import explainer
from alert_assistant import review_samples


LABELS = [
    "BENIGN",
    "DDoS",
    "DoS Slowhttptest",
    "PortScan",
    "Web Attack Brute Force",
]


def make_prediction(label, sample_number):
    return {
        "label": label,
        "probability": 0.80 + sample_number / 100,
        "top_features": [
            {
                "feature": "Flow Duration",
                "value": 100 + sample_number,
                "shap_value": 0.12,
            },
            {
                "feature": "Flow Packets/s",
                "value": 5.5 + sample_number,
                "shap_value": -0.07,
            },
            {
                "feature": "Total Fwd Packets",
                "value": 3 + sample_number,
                "shap_value": 0.04,
            },
        ],
        "flow_metrics": {"Flow Duration": 100 + sample_number},
    }


class ExplainAlertTests(unittest.TestCase):
    def setUp(self):
        explainer.clear_cache()
        sleep_patcher = patch.object(explainer.time, "sleep")
        self.mock_sleep = sleep_patcher.start()
        self.addCleanup(sleep_patcher.stop)

    def test_ten_sample_cases_cover_all_labels(self):
        calls = []

        def fake_llm(prompt):
            calls.append(prompt)
            playbook = prompt["playbook"]
            return json.dumps(
                {
                    "giai_thich": "Giải thích dựa trên các tín hiệu và playbook đã cung cấp.",
                    "muc_do": playbook["muc_do_nghiem_trong"],
                    "goi_y_xu_ly": playbook["buoc_xu_ly"][:3],
                },
                ensure_ascii=False,
            )

        with patch.object(explainer, "_request_llm", side_effect=fake_llm):
            results = [
                explainer.explain_alert(make_prediction(label, number))
                for number, label in enumerate(LABELS * 2)
            ]

        self.assertEqual(len(results), 10)
        self.assertEqual(len(calls), 10)
        for result, label, prompt in zip(results, LABELS * 2, calls):
            self.assertEqual(result["label"], label)
            self.assertEqual(result["muc_do"], prompt["playbook"]["muc_do_nghiem_trong"])
            self.assertEqual(len(result["goi_y_xu_ly"]), 3)

    def test_invalid_json_retries_max_attempts_then_uses_playbook(self):
        prediction = make_prediction("DDoS", 1)
        with patch.object(
            explainer,
            "_request_llm",
            side_effect=["not json"] * explainer.MAX_ATTEMPTS,
        ) as request:
            result = explainer.explain_alert(prediction)

        self.assertEqual(request.call_count, explainer.MAX_ATTEMPTS)
        self.assertEqual(result["nguon"], "playbook_fallback")
        self.assertEqual(result["label"], "DDoS")
        self.assertEqual(result["goi_y_xu_ly"], explainer.PLAYBOOKS["DDoS"]["buoc_xu_ly"])
        self.assertEqual(
            self.mock_sleep.call_args_list,
            [call(10), call(20), call(40)],
        )

    def test_successful_result_is_cached(self):
        prediction = make_prediction("PortScan", 3)
        response = json.dumps(
            {
                "giai_thich": "Có tín hiệu cần kiểm chứng trong log.",
                "muc_do": explainer.PLAYBOOKS["PortScan"]["muc_do_nghiem_trong"],
                "goi_y_xu_ly": explainer.PLAYBOOKS["PortScan"]["buoc_xu_ly"][:3],
            },
            ensure_ascii=False,
        )
        with patch.object(explainer, "_request_llm", return_value=response) as call:
            first = explainer.explain_alert(prediction)
            second = explainer.explain_alert(prediction)

        self.assertEqual(call.call_count, 1)
        self.assertEqual(first, second)

    def test_missing_feature_value_is_rejected(self):
        prediction = make_prediction("BENIGN", 4)
        del prediction["top_features"][0]["value"]
        with self.assertRaisesRegex(ValueError, "Thiếu giá trị"):
            explainer.explain_alert(prediction)

    def test_llm_cannot_override_prediction_label_and_falls_back_after_max_attempts(self):
        prediction = make_prediction("DDoS", 5)
        changed_label_response = json.dumps(
            {
                "label": "BENIGN",
                "giai_thich": "Có tín hiệu cần kiểm chứng.",
                "muc_do": explainer.PLAYBOOKS["DDoS"]["muc_do_nghiem_trong"],
                "goi_y_xu_ly": explainer.PLAYBOOKS["DDoS"]["buoc_xu_ly"][:3],
            },
            ensure_ascii=False,
        )
        with patch.object(
            explainer,
            "_request_llm",
            side_effect=[changed_label_response] * explainer.MAX_ATTEMPTS,
        ) as request:
            result = explainer.explain_alert(prediction)

        self.assertEqual(request.call_count, explainer.MAX_ATTEMPTS)
        self.assertEqual(result["label"], "DDoS")
        self.assertEqual(result["nguon"], "playbook_fallback")
        self.assertEqual(
            self.mock_sleep.call_args_list,
            [call(10), call(20), call(40)],
        )

    def test_http_401_does_not_retry_and_uses_playbook(self):
        prediction = make_prediction("DDoS", 7)
        unauthorized = HTTPError(
            "https://llm.example.test/chat/completions",
            401,
            "Unauthorized",
            None,
            None,
        )
        with patch.object(
            explainer,
            "_request_llm",
            side_effect=unauthorized,
        ) as request:
            result = explainer.explain_alert(prediction)

        self.assertEqual(request.call_count, 1)
        self.mock_sleep.assert_not_called()
        self.assertEqual(result["nguon"], "playbook_fallback")
        self.assertEqual(result["label"], "DDoS")

    def test_http_429_retries_twice_then_returns_llm_result(self):
        prediction = make_prediction("PortScan", 8)
        rate_limited = HTTPError(
            "https://llm.example.test/chat/completions",
            429,
            "Too Many Requests",
            None,
            None,
        )
        success = json.dumps(
            {
                "giai_thich": "Có tín hiệu cần kiểm chứng trong log.",
                "muc_do": explainer.PLAYBOOKS["PortScan"]["muc_do_nghiem_trong"],
                "goi_y_xu_ly": explainer.PLAYBOOKS["PortScan"]["buoc_xu_ly"][:3],
            },
            ensure_ascii=False,
        )
        with patch.object(
            explainer,
            "_request_llm",
            side_effect=[rate_limited, rate_limited, success],
        ) as request:
            result = explainer.explain_alert(prediction)

        self.assertEqual(request.call_count, 3)
        self.assertEqual(self.mock_sleep.call_args_list, [call(10), call(20)])
        self.assertEqual(result["nguon"], "llm")

    def test_ip_and_absolute_timestamp_are_not_sent(self):
        prediction = make_prediction("PortScan", 6)
        prediction["flow_metrics"]["Source IP"] = "203.0.113.10"
        with self.assertRaisesRegex(ValueError, "Không gửi trường"):
            explainer.explain_alert(prediction)


class ReviewSamplesTests(unittest.TestCase):
    def test_selects_two_unique_samples_for_each_of_five_labels(self):
        labels = sorted(review_samples.EXPECTED_LABELS)
        source = pd.DataFrame(
            {
                "Flow Duration": range(10),
                "Label": [label for label in labels for _ in range(2)],
            }
        )
        with patch.object(review_samples.pd, "read_parquet", return_value=source):
            selected = review_samples.select_review_samples(
                ["source.parquet"],
                ["Flow Duration"],
                review_samples.EXPECTED_LABELS,
            )

        self.assertEqual(len(selected), 10)
        self.assertTrue(selected["Label_Name"].value_counts().eq(2).all())
        self.assertEqual(selected["Flow Duration"].nunique(), 10)

    def test_overwrites_old_results_with_exactly_ten_samples(self):
        results = [{"sample": number} for number in range(1, 11)]
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "review_results.json"
            output_path.write_text('[{"old": true}]', encoding="utf-8")
            with patch.object(review_samples, "OUTPUT_PATH", output_path):
                review_samples.save_review_results(results)

            saved = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, results)
            self.assertEqual(len(saved), 10)
            self.assertEqual(list(Path(temp_dir).iterdir()), [output_path])

    def test_rejects_output_with_not_exactly_ten_samples(self):
        with self.assertRaisesRegex(ValueError, "Chỉ lưu đúng 10"):
            review_samples.save_review_results([{"sample": 1}])


if __name__ == "__main__":
    unittest.main()
