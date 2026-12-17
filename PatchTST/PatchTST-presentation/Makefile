XELATEX ?= /Library/TeX/texbin/xelatex
PDFTOPPM ?= /opt/homebrew/bin/pdftoppm
TEXFLAGS = -halt-on-error -interaction=nonstopmode -file-line-error -output-directory=.build

.PHONY: all preview
all: main.pdf

main.pdf: main.tex Makefile figures/patchtst_cnn.pdf figures/attention_inputs.tex figures/fig3_ili.png
	mkdir -p .build
	$(XELATEX) $(TEXFLAGS) main.tex
	$(XELATEX) $(TEXFLAGS) main.tex
	cp .build/main.pdf main.pdf

figures/patchtst_cnn.pdf: figures/patchtst_cnn.tex
	mkdir -p .build
	$(XELATEX) $(TEXFLAGS) $<
	cp .build/patchtst_cnn.pdf $@

figures/patchtst_cnn.png: figures/patchtst_cnn.pdf
	$(PDFTOPPM) -png -r 300 -singlefile $< figures/patchtst_cnn

preview: main.pdf figures/patchtst_cnn.png
	mkdir -p preview
	$(PDFTOPPM) -png -r 150 main.pdf preview/slide
