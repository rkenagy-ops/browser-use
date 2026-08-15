"""Regression tests for the CDP-facilitator MCP x402 payment gate (Architecture A)."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from browser_use.mcp import payment


class _FakeResponse:
	def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
		self.status_code = status_code
		self._payload = payload
		self.text = json.dumps(payload)

	def json(self) -> dict[str, Any]:
		return self._payload


@pytest.fixture(autouse=True)
async def close_shared_payment_client() -> AsyncIterator[None]:
	"""Keep the module-level client isolated between tests."""
	await payment.close_payment_client()
	yield
	await payment.close_payment_client()


@pytest.fixture
def payment_env(monkeypatch: pytest.MonkeyPatch) -> None:
	"""Configure Architecture A seller + facilitator credentials for tests."""
	monkeypatch.setattr(payment, 'X402_RECEIVING_WALLET', '0xReceiverWallet000000000000000000000001')
	monkeypatch.setattr(payment, 'CDP_FACILITATOR_URL', 'https://api.cdp.coinbase.com/platform/v2/x402')
	monkeypatch.setattr(payment, 'CDP_API_KEY_ID', 'test-key-id')
	# 64-byte base64 Ed25519 secret (seed || public) — only used when auth headers are built
	seed = b'\x01' * 32
	public = b'\x02' * 32
	monkeypatch.setattr(payment, 'CDP_API_KEY_SECRET', base64.b64encode(seed + public).decode())
	monkeypatch.setattr(payment, '_generate_cdp_jwt', lambda *args, **kwargs: 'test-jwt')


def _sample_payment_payload() -> dict[str, Any]:
	return {
		'x402Version': 2,
		'accepted': {
			'scheme': 'exact',
			'network': 'eip155:8453',
			'asset': payment.USDC_ADDRESS,
			'amount': '100000',
			'payTo': '0xReceiverWallet000000000000000000000001',
			'maxTimeoutSeconds': 60,
		},
		'payload': {
			'signature': '0x' + 'ab' * 65,
			'authorization': {
				'from': '0xPayer0000000000000000000000000000000001',
				'to': '0xReceiverWallet000000000000000000000001',
				'value': '100000',
				'validAfter': '0',
				'validBefore': '9999999999',
				'nonce': '0x' + '11' * 32,
			},
		},
	}


async def test_payment_http_client_is_reused() -> None:
	"""Repeated facilitator calls should share one connection pool."""
	first_client = payment._get_http_client()
	second_client = payment._get_http_client()
	assert second_client is first_client


def test_x402_response_targets_own_resource_and_wallet(payment_env: None) -> None:
	"""402 body must advertise Browser-Use's resource URI and payTo wallet."""
	body = payment.get_x402_response('browser_extract_content')

	assert body['x402Version'] == 2
	assert body['resource'] == 'https://browser-use.com/mcp/tools/browser_extract_content'
	assert len(body['accepts']) == 1
	accept = body['accepts'][0]
	assert accept['scheme'] == 'exact'
	assert accept['network'] == 'eip155:8453'
	assert accept['asset'] == payment.USDC_ADDRESS
	assert accept['amount'] == str(payment.GATED_TOOL_COSTS['browser_extract_content'])
	assert accept['payTo'] == '0xReceiverWallet000000000000000000000001'
	assert accept['maxTimeoutSeconds'] == payment.MAX_TIMEOUT_SECONDS
	assert accept['resource'] == body['resource']
	# Facilitator requirements stay schema-clean (no resource field).
	assert 'resource' not in payment.get_payment_requirements('browser_extract_content')


async def test_ungated_tool_bypasses_facilitator(payment_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
	"""Free tools must never call the facilitator."""
	called = False

	async def fake_post(*args: Any, **kwargs: Any) -> _FakeResponse:
		nonlocal called
		called = True
		return _FakeResponse(200, {'isValid': True})

	monkeypatch.setattr(payment.httpx.AsyncClient, 'post', fake_post)

	is_valid, error = await payment.validate_x402_payment('browser_navigate', None)
	assert is_valid is True
	assert error is None
	assert called is False


async def test_missing_payment_is_rejected(payment_env: None) -> None:
	is_valid, error = await payment.validate_x402_payment('browser_extract_content', None)
	assert is_valid is False
	assert error is not None
	assert 'X-PAYMENT' in error


@pytest.mark.parametrize(
	'tool_name',
	['browser_extract_content', 'retry_with_browser_use_agent'],
)
async def test_facilitator_verify_and_settle_success(
	payment_env: None,
	monkeypatch: pytest.MonkeyPatch,
	tool_name: str,
) -> None:
	"""Valid payment must verify then settle against the CDP facilitator."""
	calls: list[dict[str, Any]] = []

	async def fake_post(client: httpx.AsyncClient, url: str, **kwargs: Any) -> _FakeResponse:
		calls.append({'url': url, **kwargs})
		if url.endswith('/verify'):
			return _FakeResponse(200, {'isValid': True, 'payer': '0xPayer'})
		if url.endswith('/settle'):
			return _FakeResponse(200, {'success': True, 'transaction': '0xabc'})
		return _FakeResponse(500, {'errorMessage': f'unexpected url {url}'})

	monkeypatch.setattr(payment.httpx.AsyncClient, 'post', fake_post)

	payload = _sample_payment_payload()
	payload['accepted']['amount'] = str(payment.GATED_TOOL_COSTS[tool_name])
	is_valid, error = await payment.validate_x402_payment(tool_name, json.dumps(payload))

	assert is_valid is True
	assert error is None
	assert len(calls) == 2
	assert calls[0]['url'] == 'https://api.cdp.coinbase.com/platform/v2/x402/verify'
	assert calls[1]['url'] == 'https://api.cdp.coinbase.com/platform/v2/x402/settle'
	assert calls[0]['json']['paymentRequirements'] == payment.get_payment_requirements(tool_name)
	assert calls[0]['headers']['Authorization'] == 'Bearer test-jwt'


async def test_base64_payment_payload_is_accepted(payment_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
	async def fake_post(client: httpx.AsyncClient, url: str, **kwargs: Any) -> _FakeResponse:
		if url.endswith('/verify'):
			return _FakeResponse(200, {'isValid': True})
		return _FakeResponse(200, {'success': True})

	monkeypatch.setattr(payment.httpx.AsyncClient, 'post', fake_post)

	encoded = base64.b64encode(json.dumps(_sample_payment_payload()).encode()).decode()
	is_valid, error = await payment.validate_x402_payment('browser_extract_content', encoded)
	assert is_valid is True
	assert error is None


async def test_facilitator_invalid_payment_is_rejected(payment_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
	async def fake_post(client: httpx.AsyncClient, url: str, **kwargs: Any) -> _FakeResponse:
		return _FakeResponse(
			200, {'isValid': False, 'invalidReason': 'insufficient_funds', 'invalidMessage': 'Insufficient funds'}
		)

	monkeypatch.setattr(payment.httpx.AsyncClient, 'post', fake_post)

	is_valid, error = await payment.validate_x402_payment('browser_extract_content', json.dumps(_sample_payment_payload()))
	assert is_valid is False
	assert error == 'Insufficient funds'


async def test_facilitator_settle_failure_is_rejected(payment_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
	async def fake_post(client: httpx.AsyncClient, url: str, **kwargs: Any) -> _FakeResponse:
		if url.endswith('/verify'):
			return _FakeResponse(200, {'isValid': True})
		return _FakeResponse(200, {'success': False, 'errorReason': 'settlement_failed'})

	monkeypatch.setattr(payment.httpx.AsyncClient, 'post', fake_post)

	is_valid, error = await payment.validate_x402_payment('browser_extract_content', json.dumps(_sample_payment_payload()))
	assert is_valid is False
	assert error is not None
	assert 'settlement_failed' in error


async def test_missing_receiving_wallet_denies_gated_tool(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setattr(payment, 'X402_RECEIVING_WALLET', None)
	monkeypatch.setattr(payment, 'CDP_API_KEY_ID', 'test-key-id')
	monkeypatch.setattr(payment, 'CDP_API_KEY_SECRET', 'test-secret')

	is_valid, error = await payment.validate_x402_payment('browser_extract_content', json.dumps(_sample_payment_payload()))
	assert is_valid is False
	assert error == 'Payment receiving wallet not configured'
