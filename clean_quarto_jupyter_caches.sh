jcl() {
    local output ids
    local -a all keep remove

    output=$(PYTHONWARNINGS=ignore uv run jcache cache list) || return
    ids=$(awk 'NR>2 && NF {print $1}' <<< "$output") || return
    [[ -n $ids ]] && all=("${(@f)ids}")

    output=$(PYTHONWARNINGS=ignore uv run jcache cache list --latest-only) || return
    ids=$(awk 'NR>2 && NF {print $1}' <<< "$output") || return
    [[ -n $ids ]] && keep=("${(@f)ids}")

    (( $#all )) || return 0
    (( $#keep )) || { print -u2 "No latest caches found; refusing to remove caches"; return 1; }

    remove=("${(@)all:|keep}")
    (( $#remove )) && uv run jcache cache remove "${remove[@]}"
    return 0
}

paths=(
    "/home/marie/parvus/prog/mint/ai/fl"
    "/home/marie/parvus/prog/mint/ai/jxai"
    "/home/marie/parvus/prog/mint/ai/jxintro"
    "/home/marie/parvus/prog/mint/ai/pt1"
    "/home/marie/parvus/prog/mint/ai/pt2"
    "/home/marie/parvus/prog/mint/ai/sklearn"
    "/home/marie/parvus/prog/mint/python"
    "/home/marie/parvus/prog/mint/python/cudf"
    "/home/marie/parvus/prog/mint/python/hss"
    "/home/marie/parvus/prog/mint/python/intro"
    "/home/marie/parvus/prog/mint/python/llm"
    "/home/marie/parvus/prog/mint/python/nlp"
    "/home/marie/parvus/prog/mint/python/pl"
)

for p in "${paths[@]}"; do
    cd "$p" &&
	echo "$p" &&
	jcl
done
