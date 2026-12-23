"""Adrien D. Thomas / Genesis X Metabolic 001. Synthetic units, single writer."""
from .heartbeat_service import AutomaticHeartbeatService


class ReservedHeartbeat:
    """Opt-in admission accounting. The caller supplies all costs and authority.

    Charges attempts even on failure. Recovery only reconciles existing work.
    The budget lasts for this instance and cannot enforce OS resource limits.
    """
    def __init__(self, service: AutomaticHeartbeatService, energy: int, reserve: int):
        if type(energy) is not int or type(reserve) is not int or not 0 <= reserve <= energy:
            raise ValueError("Invalid resource limits")
        self.service = service
        self.initial = energy
        self.reserve = reserve
        self._consumed = 0

    @property
    def remaining(self):
        return self.initial - self._consumed

    def _charge(self, cost, authorized, floor):
        if authorized is not True:
            raise PermissionError("Explicit authorization required")
        if type(cost) is not int or not 0 < cost <= self.remaining - floor:
            raise ValueError("Invalid or unavailable budget")
        self._consumed += cost

    def run_once(self, cost, *, authorized=False, **inputs):
        self._charge(cost, authorized, self.reserve)
        return self.service.run_once(**inputs)

    def recover(self, cost, *, authorized=False):
        self._charge(cost, authorized, 0)
        if self.service._export_blocked:
            raise RuntimeError("Reopen service to reconcile RSI export")
        self.service._recover_brain_results()
        self.service._retry_receipt()
