from ipaddress import ip_address, ip_network
from http.server import CGIHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


LAN = ip_network("192.168.0.0/24")
API_PATH = "/cgi-bin/num_api.py"
TEST_PATH = "/cgi-bin/run_tests.py"
CGI_PATHS = {API_PATH, TEST_PATH}


class RestrictedCGIHandler(CGIHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def is_cgi(self):
        path = urlsplit(self.path).path
        if path not in CGI_PATHS:
            return False
        if path == API_PATH and self.command != "GET":
            return False
        if path == TEST_PATH and self.command != "POST":
            return False
        self.cgi_info = ("/cgi-bin", self.path.removeprefix("/cgi-bin/"))
        return True

    def translate_path(self, path):
        request_path = urlsplit(path).path
        if request_path == "/cgi-bin" or request_path.startswith("/cgi-bin/"):
            allowed = (
                request_path == API_PATH and self.command == "GET"
            ) or (
                request_path == TEST_PATH and self.command == "POST"
            )
            if not allowed:
                return str(Path(__file__).with_name(".not-found"))
        elif request_path.endswith(".py"):
            return str(Path(__file__).with_name(".not-found"))
        return super().translate_path(path)

    def do_GET(self):
        if urlsplit(self.path).path == TEST_PATH:
            self.send_error(405, "Use POST to run tests")
            return
        super().do_GET()

    def do_HEAD(self):
        if urlsplit(self.path).path.startswith("/cgi-bin"):
            self.send_error(405, "CGI endpoints do not support HEAD")
            return
        super().do_HEAD()

    def do_POST(self):
        if urlsplit(self.path).path != TEST_PATH:
            self.send_error(405, "POST is only enabled for the test runner")
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400, "Invalid Content-Length")
            return
        if content_length != 0:
            self.send_error(400, "Request body is not accepted")
            return
        super().do_POST()


class LANOnlyHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32

    def verify_request(self, request, client_address):
        address = ip_address(client_address[0])
        return address.is_loopback or address in LAN


if __name__ == "__main__":
    LANOnlyHTTPServer(("0.0.0.0", 8000), RestrictedCGIHandler).serve_forever()
