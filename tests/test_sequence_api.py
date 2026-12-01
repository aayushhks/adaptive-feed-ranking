from threading import Thread
import unittest
from unittest.mock import patch
from feedrank.sequence_api import open_server, request


class APIContract(unittest.TestCase):
    def test_routes_parameters_and_shared_bundle(self):
        bundle=object()
        response={"history_band":"0","selected":"itemcf","videos":[33,22]}
        with patch("feedrank.sequence_api.recommend",return_value=response) as score, open_server(bundle) as s:
            server_thread=Thread(target=s.serve_forever,daemon=True)
            server_thread.start()
            try:
                self.assertEqual(request(s.server_port,"/healthz"),(200,{"ready":True}))
                self.assertEqual(request(s.server_port,"/unknown")[0],404)
                for q in ("", "user=-1", "user=a", "user=9&user=7", "user=7&extra=3",
                          "user=9999999999999999999", "user=7&policy=unknown"):
                    self.assertEqual(request(s.server_port,"/v1/recommendations?"+q)[0],400)
                score.assert_not_called()
                self.assertEqual(request(s.server_port,"/v1/recommendations?user=42"),(200,response))
                score.assert_called_with(bundle,42,"router")
                self.assertEqual(request(s.server_port,"/v1/recommendations?user=9&policy=ordered"),(200,response))
                score.assert_called_with(bundle,9,"ordered")
            finally:
                s.shutdown()
                server_thread.join()
