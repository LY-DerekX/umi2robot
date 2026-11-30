"""验收结论标签（v0.3）。证据登记和四层验收共用，放在包的根上，管线和验收层都可以引用，互不依赖。

放行点的五种结论（pass、warn、fixable、incomplete、fail）决定数据往哪走。这四个标签决定能对外说什么。
"""
PASS_L, FAIL_L, INSUFF_L, NA_L = "通过", "未通过", "证据不足", "不适用"
LABELS = (PASS_L, FAIL_L, INSUFF_L, NA_L)
