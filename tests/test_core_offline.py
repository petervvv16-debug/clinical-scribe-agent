import os
import sqlite3
import tempfile
import unittest

os.environ.setdefault("MODEL_PROVIDER", "deepseek")
os.environ.setdefault("DEEPSEEK_API_KEY", "offline-test-placeholder")

from db_init import init_database
from rag_engine import ClinicalRAGEngine
from feedback_log import init_feedback_log_table, log_feedback
from agent_core import SafetyAlert, alerts_without_local_guideline_support


class TestClinicalScribeOffline(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "test_clinic.db")
        init_database(self.db_path)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_init_database_tables_populated(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        profiles_cnt = cur.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
        icd_cnt = cur.execute("SELECT COUNT(*) FROM icd10_dict").fetchone()[0]
        rules_cnt = cur.execute("SELECT COUNT(*) FROM clinical_guidelines").fetchone()[0]
        conn.close()

        self.assertGreaterEqual(profiles_cnt, 4)
        self.assertGreater(icd_cnt, 0)
        self.assertGreater(rules_cnt, 0)

    def test_rag_engine_retrieval(self):
        engine = ClinicalRAGEngine(db_path=self.db_path)
        icd_result = engine.retrieve_icd10_candidates("发烧 嗓子疼 扁桃体肿大", top_k=3)
        self.assertIsInstance(icd_result, str)
        self.assertTrue(len(icd_result.strip()) > 0)

        guidelines = engine.retrieve_clinical_guidelines("青霉素过敏 头孢克肟 饮酒", top_k=3)
        self.assertTrue(len(guidelines) > 0)
        self.assertIn("rule_id", guidelines[0])
        self.assertIn("citation", guidelines[0])

    def test_alerts_without_local_guideline_support(self):
        guidelines = [
            {"rule_id": "G002", "citation": "《国家抗微生物治疗指南》第3版"},
        ]
        alerts = [
            SafetyAlert(
                risk_title="交叉过敏风险",
                detail="青霉素过敏慎用头孢",
                guideline_citation="G002 《国家抗微生物治疗指南》第3版",
            ),
            SafetyAlert(
                risk_title="未命中本地规则的风险",
                detail="某通用药理提醒",
                guideline_citation="通用药理学常识",
            ),
        ]
        unmatched = alerts_without_local_guideline_support(alerts, guidelines)
        self.assertEqual(len(unmatched), 1)
        self.assertEqual(unmatched[0].risk_title, "未命中本地规则的风险")

    def test_feedback_log_persistence(self):
        init_feedback_log_table(self.db_path)
        log_feedback(
            profile_id="P001",
            feedback_type="rag_miss",
            source_node="safety_check",
            input_text="测试输入",
            model_output="{}",
            detail="未命中本地规则",
            db_path=self.db_path,
        )
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT profile_id, feedback_type, source_node FROM agent_feedback_log"
        ).fetchall()
        conn.close()
        self.assertEqual(rows, [("P001", "rag_miss", "safety_check")])


if __name__ == "__main__":
    unittest.main()
