LATEXMK ?= latexmk
FIGURES := $(wildcard figures/*.pdf figs/*.pdf)

.PHONY: all main.pdf
all: main.pdf

main.pdf: main.tex authors.tex intro.tex methods.tex bootstrapping.tex appendix.tex results.tex discussion.tex references.bib numbers.tex table_results.tex $(FIGURES)
	$(LATEXMK) -g -pdf -interaction=nonstopmode -halt-on-error main.tex
