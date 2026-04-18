"""
攻击模块统一接口
"""

from .pgd import pgd_attack, pgd_attack_batch
from .mifgsm import mifgsm_attack
from .cw import cw_attack

__all__ = [
    'pgd_attack',
    'pgd_attack_batch',
    'mifgsm_attack',
    'cw_attack'
]
