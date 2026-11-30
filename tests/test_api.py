
import math
import unittest

from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.main import app, FlowInput
from ml.inference import selected_features, train_medians


class TestAURAIDSAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def make_valid_flow(self):
        return {
            feature: float(train_medians[feature])
            for feature in selected_features
        }

    def test_home_endpoint(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["selected_features"], 30)

    def test_valid_prediction(self):
        response = self.client.post(
            "/predict",
            json={"flows": [self.make_valid_flow()]}
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total_flows"], 1)
        self.assertTrue(data["predictions"][0]["predicted_class"])
        self.assertGreaterEqual(data["predictions"][0]["confidence"], 0)
        self.assertLessEqual(data["predictions"][0]["confidence"], 1)

    def test_missing_feature_rejected(self):
        response = self.client.post(
            "/predict",
            json={"flows": [{"Destination Port": 443}]}
        )
        self.assertEqual(response.status_code, 422)

    def test_extra_feature_rejected(self):
        flow = self.make_valid_flow()
        flow["Unexpected Feature"] = 1
        response = self.client.post(
            "/predict",
            json={"flows": [flow]}
        )
        self.assertEqual(response.status_code, 422)

    def test_batch_limit_rejected(self):
        response = self.client.post(
            "/predict",
            json={"flows": [{} for _ in range(1001)]}
        )
        self.assertEqual(response.status_code, 422)

    def test_nan_rejected_by_complete_model(self):
        flow = self.make_valid_flow()
        flow[selected_features[0]] = math.nan

        with self.assertRaises(ValidationError):
            FlowInput.model_validate(flow)


if __name__ == "__main__":
    unittest.main()
