import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# Define the webpages and their content
webpages = {
    'stack_datastructure_wiki': """
Stack (abstract data type)
From Wikipedia, the free encyclopedia
In computer science, a stack or LIFO (last in, first out) is an abstract data type
that serves as a collection of elements, with two principal operations: push, which
adds an element to the collection, and pop, which removes the last element that was added.
The term LIFO stems from the fact that, using these operations, each element "popped off"
a stack in series of pushes and pops is the last (most recent) element that was "pushed into"
within the sequence.
""",

    'stack_cprogramming': """
The Stack Data Structure in C and C++
By Alex Allain
The stack is a common data structure for representing things that need to maintained in
a particular order. For instance, when a function calls another function, which in turn
calls a third function, it's important that the third function return back to the second
function rather than the first.
One way to think about this implementation is to think of functions as being stacked on
top of each other; the last one added to the stack is the first one taken off.
""",

    'stack_oracle': """
oracle javase 7 docs api java util Stack jdk

public class Stack<E>
extends Vector<E>
The Stack class represents a last-in-first-out (LIFO) stack of objects. It extends class
Vector with five operations that allow a vector to be treated as a stack. The usual push
and pop operations are provided, as well as a method to peek at the top item on the stack.
""",

    'stackoverflow': """
stack overflow
Java - how to repair malformed JSON?
linux kernel-device tree-pass data from parent to child
Does std::make_shared perform value initialization (GCC and clang disagree)?
undefined reference to self-written function
C++ Undefined Reference to vtable and inheritance
""",

    'stacklighting': """
stack residential commercial careers
Meet stack The first responsive light bulb
Let stack keep your home comfortable
techcrunch cnet FastCompany Bloomberg Wired
""",

    'stackmagazine': """
Stack
Magazines that matter
Discover a different independent magazine every month
The Eighty-Eight
Fiera
The Rec
Put a egg on it
Subscribe to stack today
"""
}

# Create the link structure based on content similarity
# Programming-related pages link to each other
# Non-programming pages are isolated
link_structure = {
    'stack_datastructure_wiki': ['stack_cprogramming', 'stack_oracle', 'stackoverflow'],
    'stack_cprogramming': ['stack_datastructure_wiki', 'stack_oracle'],
    'stack_oracle': ['stack_datastructure_wiki', 'stack_cprogramming', 'stackoverflow'],
    'stackoverflow': ['stack_datastructure_wiki', 'stack_oracle', 'stack_cprogramming'],
    'stacklighting': [],
    'stackmagazine': []
}

# Get list of pages in consistent order
pages = list(webpages.keys())
n = len(pages)
print(f"Number of webpages: {n}")
print(f"Pages: {pages}")

# Create adjacency matrix
adj_matrix = np.zeros((n, n))

for i, page in enumerate(pages):
    for linked_page in link_structure[page]:
        if linked_page in pages:
            j = pages.index(linked_page)
            adj_matrix[i, j] = 1

print("\n" + "="*50)
print("Adjacency Matrix (Row = Source, Column = Destination)")
print("="*50)
for i, page in enumerate(pages):
    row_str = " ".join([f"{int(adj_matrix[i,j])}" for j in range(n)])
    print(f"{page:25} | {row_str}")

# Convert to column-stochastic matrix (transition matrix)
# For each column, normalize so it sums to 1 (each column represents incoming links)
transition_matrix = np.zeros((n, n))

for j in range(n):
    column_sum = np.sum(adj_matrix[:, j])
    if column_sum > 0:
        transition_matrix[:, j] = adj_matrix[:, j] / column_sum
    else:
        # Handle dangling nodes (nodes with no outgoing links)
        # Distribute equally to all nodes
        transition_matrix[:, j] = 1 / n

print("\n" + "="*50)
print("Transition Matrix (Column-Stochastic)")
print("="*50)
np.set_printoptions(precision=3, suppress=True)
print(transition_matrix)

# PageRank parameters
damping_factor = 0.85  # Typical value used by Google
tolerance = 1e-6       # Convergence tolerance
max_iterations = 100

print("\n" + "="*50)
print(f"Running PageRank Algorithm")
print(f"Damping Factor: {damping_factor}")
print(f"Tolerance: {tolerance}")
print(f"Max Iterations: {max_iterations}")
print("="*50)

# Initialize PageRank scores (equal for all pages)
pagerank = np.ones(n) / n
print(f"\nInitial PageRank scores: {pagerank}")

# Power iteration method
for iteration in range(max_iterations):
    old_pagerank = pagerank.copy()

    # PageRank formula: PR = (1-d)*e/n + d*M*PR
    # Where M is the transition matrix, e is a vector of ones
    pagerank = (1 - damping_factor) / n + damping_factor * transition_matrix @ old_pagerank

    # Check for convergence
    diff = np.abs(pagerank - old_pagerank).max()
    if diff < tolerance:
        print(f"\nConverged after {iteration + 1} iterations")
        print(f"Final difference: {diff:.8f}")
        break

else:
    print(f"\nDid not converge after {max_iterations} iterations")
    print(f"Final difference: {diff:.8f}")

# Display results
print("\n" + "="*50)
print("PageRank Scores (Ranked)")
print("="*50)

# Sort pages by PageRank score
ranked_pages = sorted([(page, score) for page, score in zip(pages, pagerank)],
                      key=lambda x: x[1], reverse=True)

for rank, (page, score) in enumerate(ranked_pages, 1):
    print(f"{rank}. {page:25} {score:.6f}")

# Show top 5 pages
print("\n" + "="*50)
print("TOP 5 PAGES BY PAGERANK SCORE")
print("="*50)
for rank, (page, score) in enumerate(ranked_pages[:5], 1):
    print(f"{rank}. {page}")
    print(f"   PageRank Score: {score:.6f}")
    print(f"   Outgoing Links: {link_structure[page] if link_structure[page] else 'None'}")
    print()

# Visualization
plt.figure(figsize=(10, 6))
plt.bar(range(n), [score for _, score in ranked_pages], color='steelblue')
plt.xticks(range(n), [page for page, _ in ranked_pages], rotation=45, ha='right')
plt.ylabel('PageRank Score')
plt.title('PageRank Scores for All Webpages')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('q2_pagerank_scores.png', dpi=150, bbox_inches='tight')
print("Saved PageRank scores plot to q2_pagerank_scores.png")

# Network visualization
plt.figure(figsize=(12, 10))

# Position nodes in a circle
angles = np.linspace(0, 2*np.pi, n, endpoint=False)
positions = {}
for i, page in enumerate(pages):
    positions[page] = (np.cos(angles[i]), np.sin(angles[i]))

# Draw edges (links)
for i, page in enumerate(pages):
    for linked_page in link_structure[page]:
        if linked_page in pages:
            x_start, y_start = positions[page]
            x_end, y_end = positions[linked_page]
            plt.arrow(x_start, y_start, x_end-x_start, y_end-y_start,
                     head_width=0.05, head_length=0.05, fc='lightgray', ec='lightgray')

# Draw nodes with size proportional to PageRank
for i, (page, score) in enumerate(ranked_pages):
    x, y = positions[page]
    # Scale size by PageRank score
    size = 1000 + score * 3000
    plt.scatter(x, y, s=size, c='steelblue', alpha=0.6, edgecolors='black')

    # Add page names
    plt.text(x*1.15, y*1.15, page, fontsize=9, ha='center')

plt.title('Link Structure of Webpages\n(Node size proportional to PageRank score)')
plt.axis('off')
plt.tight_layout()
plt.savefig('q2_network_graph.png', dpi=150, bbox_inches='tight')
print("Saved network graph to q2_network_graph.png")

# Discussion and Analysis
print("="*50)
print("INTERPRETATION OF RESULTS")
print("="*50)
print("""
The PageRank algorithm assigns importance scores to webpages based on the
link structure. A page receives a higher score if:
1. It is linked by many other important pages
2. It links to few other pages (the "vote" is more concentrated)

In this web graph:
- Programming-related pages (stack_datastructure_wiki, stack_cprogramming,
  stack_oracle, stackoverflow) form a connected component where they all
  link to each other. This creates a "link farm" effect where they all
  boost each other's PageRank.

- stacklighting and stackmagazine are isolated nodes with no links,
  so they receive the minimum PageRank score (just from the damping factor).

The scores are distributed equally among the programming pages because
they all have similar linking patterns in this simplified graph.
""")

print("="*50)
print("LIMITATIONS OF THIS ANALYSIS")
print("="*50)
print("""
1. Simplified Link Structure: In real-world scenarios, link graphs are
   much more complex with thousands or millions of nodes. Our analysis
   uses only 6 nodes.

2. Artificial Links: The link structure was manually created based on
   content similarity. In practice, links should be extracted from actual
   HTML content.

3. Small Sample Size: With only 6 nodes, the PageRank values don't have
   much room to differentiate between pages.

4. No Link Weights: All links are treated equally. In reality, some
   links might be more important (e.g., links in the main content vs.
   links in footers).

5. Static Snapshot: This analysis doesn't account for the dynamic
   nature of web pages and links that change over time.

6. No Link Text Analysis: PageRank doesn't consider the anchor text
   of links, which can provide valuable context about the target page.

Despite these limitations, this exercise demonstrates the core concept
of PageRank: the importance of a page is determined by the importance
of pages that link to it.
""")

print("\nAnalysis complete!")
