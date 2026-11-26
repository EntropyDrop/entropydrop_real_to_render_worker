from collections.abc import Sequence
import logging

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


logger = logging.getLogger("rq.job")
S3_NOT_FOUND_ERROR_CODES = frozenset({"404", "NoSuchKey", "NoSuchObject", "NotFound"})


def _is_not_found(error: Exception) -> bool:
    if not isinstance(error, ClientError):
        return False
    response = getattr(error, "response", {}) or {}
    code = str(response.get("Error", {}).get("Code", ""))
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return code in S3_NOT_FOUND_ERROR_CODES or status == 404


def _normalize_routes(
    proxy_url: str | None,
    proxy_urls: Sequence[str | None] | None,
    direct_fallback: bool,
) -> list[str | None]:
    routes: list[str | None] = []
    if proxy_urls is not None:
        for entry in proxy_urls:
            if isinstance(entry, str):
                cleaned = entry.strip()
                route: str | None = (
                    None
                    if not cleaned or cleaned.lower() in {"direct", "none"}
                    else cleaned
                )
            else:
                route = None
            if route not in routes:
                routes.append(route)
    elif proxy_url:
        routes.append(proxy_url)

    if direct_fallback and None not in routes:
        routes.append(None)
    if not routes:
        routes.append(None)
    return routes


class ObjectStorage:
    def __init__(
        self,
        access_key_id: str,
        secret_access_key: str,
        region: str,
        public_bucket: str,
        private_bucket: str,
        proxy_url: str | None = None,
        proxy_urls: Sequence[str | None] | None = None,
        direct_fallback: bool = False,
    ):
        self.public_bucket = public_bucket
        self.private_bucket = private_bucket
        raw_routes = _normalize_routes(proxy_url, proxy_urls, direct_fallback)
        attempts_per_route = 2 if len(raw_routes) > 1 else 3

        self._routes: list[tuple[str, object]] = []
        for route in raw_routes:
            config_options = {
                "connect_timeout": 5,
                "read_timeout": 20,
                "retries": {
                    "total_max_attempts": attempts_per_route,
                    "mode": "standard",
                },
            }
            if route:
                config_options["proxies"] = {
                    "http": route,
                    "https": route,
                }
            client = boto3.client(
                "s3",
                aws_access_key_id=access_key_id,
                aws_secret_access_key=secret_access_key,
                region_name=region,
                endpoint_url=f"https://s3.{region}.amazonaws.com",
                config=Config(**config_options),
            )
            self._routes.append((route or "direct", client))

        self.client = self._routes[0][1]
        self.last_route = self._routes[0][0]

    def _bucket(self, is_public: bool) -> str:
        return self.public_bucket if is_public else self.private_bucket

    def _execute(self, operation: str, fn):
        last_exc: Exception | None = None
        for index, (label, client) in enumerate(self._routes):
            try:
                result = fn(client)
                self.last_route = label
                return result
            except Exception as exc:
                last_exc = exc
                if _is_not_found(exc) and label == "direct":
                    raise
                if index + 1 < len(self._routes):
                    next_label = self._routes[index + 1][0]
                    logger.warning(
                        "S3 %s failed via %s (%s); falling back to %s",
                        operation,
                        label,
                        type(exc).__name__,
                        next_label,
                    )
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def download(self, key: str, is_public: bool) -> bytes:
        bucket = self._bucket(is_public)
        return self._execute(
            "download",
            lambda client: client.get_object(Bucket=bucket, Key=key)["Body"].read(),
        )

    def upload_png(self, key: str, content: bytes, is_public: bool) -> str:
        request = {
            "Bucket": self._bucket(is_public),
            "Key": key,
            "Body": content,
            "ContentType": "image/png",
        }
        if is_public:
            request["ACL"] = "public-read"
        self._execute("upload_png", lambda client: client.put_object(**request))
        return key
