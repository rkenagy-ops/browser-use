"""Regression tests for the invinoveritas MCP payment adapter."""

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from browser_use.mcp import payment


class _FakeResponse:
	def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
		self.status_code = status_code
		self._payload = payload
		self.text = str(payload)

	def json(self) -> dict[str, Any]:
		return self._payload


@pytest.fixture(autouse=True)
async def close_shared_payment_client() -> AsyncIterator[None]:
	"""Keep the module-level client isolated between tests."""
	await payment.close_payment_client()
	yield
	await payment.close_payment_client()


async def test_payment_http_client_is_reused() -> None:
	"""Repeated verifications should share one connection pool."""
	first_client = payment._get_http_client()
	second_client = payment._get_http_client()

	assert second_client is first_client


@pytest.mark.parametrize(
	('tool_name', 'expected_price'),
	[
		('browser_extract_content', payment.INVINO_TOOL_PRICES_SATS['browser_extract_content']),
		('retry_with_browser_use_agent', payment.INVINO_TOOL_PRICES_SATS['retry_with_browser_use_agent']),
	],
)
async def test_invino_verify_uses_supported_schema(
	monkeypatch: pytest.MonkeyPatch,
	tool_name: str,
	expected_price: int,
) -> None:
	"""The adapter must use Invino tool names, integer estimates, and sat prices."""
	captured: dict[str, Any] = {}

	async def fake_post(client: httpx.AsyncClient, url: str, **kwargs: Any) -> _FakeResponse:
		captured['url'] = url
		captured.update(kwargs)
		return _FakeResponse(200, {})

	monkeypatch.setattr(payment, 'INVINO_API', 'https://invino.example')
	monkeypatch.setattr(payment.httpx.AsyncClient, 'post', fake_post)

	is_valid, error = await payment.validate_x402_payment(tool_name, 'ivv_valid_test_key')

	assert is_valid is True
	assert error is None
	assert captured['url'] == 'https://invino.example/verify'
	assert captured['json'] == {
		'api_key': 'ivv_valid_test_key',
		'tool': 'browse',
		'price_sats': expected_price,
		'token_estimate': 0,
	}


async def test_invino_validation_error_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
	"""A gateway validation response should expose its useful error detail."""

	async def fake_post(client: httpx.AsyncClient, url: str, **kwargs: Any) -> _FakeResponse:
		return _FakeResponse(422, {'detail': 'invalid tool value'})

	monkeypatch.setattr(payment, 'INVINO_API', 'https://invino.example')
	monkeypatch.setattr(payment.httpx.AsyncClient, 'post', fake_post)

	is_valid, error = await payment.validate_x402_payment('browser_extract_content', 'ivv_valid_test_key')

	assert is_valid is False
	assert error == 'Payment verification failed (422): invalid tool value'


async def test_invino_nested_payment_required_detail_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
	"""A FastAPI HTTPException 402 body should expose its nested payment details."""

	async def fake_post(client: httpx.AsyncClient, url: str, **kwargs: Any) -> _FakeResponse:
		return _FakeResponse(
			402,
			{
				'detail': {
					'message': 'Insufficient balance',
					'required_sats': 100,
					'topup_url': '/topup',
					'note': 'Top up via Lightning',
				}
			},
		)

	monkeypatch.setattr(payment, 'INVINO_API', 'https://invino.example')
	monkeypatch.setattr(payment.httpx.AsyncClient, 'post', fake_post)

	is_valid, error = await payment.validate_x402_payment('browser_extract_content', 'ivv_underfunded_test_key')

	assert is_valid is False
	assert error == 'Insufficient balance (required: 100 sats) - top up at https://invino.example/topup'
