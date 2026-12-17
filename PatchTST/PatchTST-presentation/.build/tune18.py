from pathlib import Path
p=Path('main.tex')
t=Path('.build/before18/main.tex').read_text()
i=t.index(r'\begin{frame}{总结、局限与后续研究}')
s=Path('.build/insert18.tex').read_text()
a=s.index(r'\makebox')
b=s.index(r'  \end{minipage}%',a)
s=s[:a]+r'''\hspace{2mm}\begin{minipage}[c][8.8mm][c]{66.7mm}
      \raggedright\fontsize{7}{9.4}\selectfont\color{Navy}%
      \hangindent=3.6mm\makebox[3.6mm][l]{\textcolor{#2}{$\boldsymbol{\rightarrow}$}}#5\strut\par
    \end{minipage}\hspace{2mm}}%
'''+s[b:]
s=s.replace('[c][20.5mm][c]','[c][20.5mm][t]').replace(r'\raggedright'+'\n      {',r'\raggedright\vspace{1.2mm}'+'\n      {')
s=s.replace(r'\stockcard{Pale',r'\noindent\hbox to \linewidth{\stockcard{Pale').replace('\\hfill\n\\noindent\\hbox to \\linewidth{','\\hfill%\n')
s=s.replace('保留窗口统计量}\\par','保留窗口统计量}}\\par').replace('^{-8}$）}\n','^{-8}$）}}\n')
s=s.replace('引入跨因子晚融合 / 高秩读出头 / iTransformer 或市场状态门控（MASTER）',r'引入跨因子晚融合或高秩读出头，也可采用\\iTransformer 或市场状态门控（MASTER）。')
s=s.replace('按任务消融关闭 IN，或增加“IN + 绝对水平旁路”保留窗口统计量',r'按任务对比开启与关闭 IN 的效果，或采用\\“IN + 绝对水平旁路”保留窗口统计量。')
s=s.replace('并关闭冗余填充，改用截面 IC 排序损失',r'，关闭冗余填充。\\改用截面 IC 排序损失。')
s=s.replace('修补传参并改用批次无关的 Post-LN / 真 Pre-LN（分差降至 $4.47\\times10^{-8}$）',r'修补传参，改用批次无关的 Post-LN 或真 Pre-LN。\\最大分差降至 \stockvalue{$\boldsymbol{4.47\times10^{-8}}$}。')
s=s.replace('头后接线性汇总时，读出权重的秩至多为 1。TimeRecipe 中，iTransformer 对通道独立分块模型的胜场为','头接线性汇总，读出权重的秩至多为 1。\\\\TimeRecipe 中，iTransformer 胜过通道独立分块模型，')
s=s.replace('高维 $C','高维 $C').replace('组 \\stockvalue','组胜 \\stockvalue')
s=s.replace('逐股 MSE 也无法直接衡量截面排序。',r'\\逐股 MSE 与截面排序目标不一致。')
s=s.replace('若两只股票的因子轨迹仅相差一个常数，标准化后就会完全重合。模型可能因此丢失',r'\\两只股票的因子轨迹若只相差一个常数，标准化后就会完全重合。模型可能因此丢失')
s=s.replace(r'\vspace{2.4mm}',r'\vspace{2.2mm}')
p.write_text(t[:i]+s+t[i:])
