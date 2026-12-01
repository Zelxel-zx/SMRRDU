"""Comunicación entre agentes con actos de habla FIPA-ACL y pérdida de mensajes (E6)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

# Performativas usadas (subconjunto de FIPA-ACL)
INFORM = "inform"            # observaciones, creencia fusionada, tarea terminada
CFP = "cfp"                  # Contract-Net: llamado a propuestas
PROPOSE = "propose"
REFUSE = "refuse"
ACCEPT = "accept-proposal"
REJECT = "reject-proposal"
FAILURE = "failure"


@dataclass
class Message:
    performative: str
    sender: int
    receiver: int
    content: Any
    tick: int = 0


class MessageBus:
    def __init__(self, rng, p_loss: float):
        self.rng = rng
        self.p_loss = p_loss
        self.inbox: dict[int, list[Message]] = defaultdict(list)
        self.sent = 0
        self.lost = 0
        self.by_type: dict[str, int] = defaultdict(int)

    def send(self, msg: Message) -> bool:
        """Entrega el mensaje salvo que se pierda. Devuelve True si llegó."""
        self.sent += 1
        self.by_type[msg.performative] += 1
        if self.p_loss > 0 and self.rng.random() < self.p_loss:
            self.lost += 1
            return False
        self.inbox[msg.receiver].append(msg)
        return True

    def receive(self, agent_id: int) -> list[Message]:
        msgs = self.inbox.pop(agent_id, [])
        return msgs
