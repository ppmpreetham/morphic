/**
 * `std::sort` as implemented by the MSVC STL (introsort: insertion sort for ranges of at most
 * 32 elements, Tukey-ninther median guess, three-way partition, heap sort fallback). Blender's
 * official Windows builds use it, and it is not stable, so the order of equivalent elements in
 * Blender's output (e.g. `IMesh::populate_vert`, `do_dissolve`) depends on this exact algorithm.
 * Sorts `arr` in place with the strict-weak-order predicate `less`.
 */
export function msvcSort<T>(arr: T[], less: (a: T, b: T) => boolean): T[] {
  const swap = (i: number, j: number) => {
    const t = arr[i]
    arr[i] = arr[j]
    arr[j] = t
  }

  const insertionSort = (first: number, last: number) => {
    if (first === last) return
    for (let mid = first + 1; mid !== last; mid += 1) {
      let hole = mid
      const val = arr[mid]
      if (less(val, arr[first])) {
        for (let k = mid; k > first; k -= 1) arr[k] = arr[k - 1]
        arr[first] = val
      } else {
        for (let prev = hole - 1; less(val, arr[prev]); hole = prev, prev -= 1) arr[hole] = arr[prev]
        arr[hole] = val
      }
    }
  }

  const med3 = (first: number, mid: number, last: number) => {
    if (less(arr[mid], arr[first])) swap(mid, first)
    if (less(arr[last], arr[mid])) {
      swap(last, mid)
      if (less(arr[mid], arr[first])) swap(mid, first)
    }
  }

  const guessMedian = (first: number, mid: number, last: number) => {
    const count = last - first
    if (40 < count) {
      const step = (count + 1) >> 3
      const twoStep = step << 1
      med3(first, first + step, first + twoStep)
      med3(mid - step, mid, mid + step)
      med3(last - twoStep, last - step, last)
      med3(first + step, mid, last - step)
    } else {
      med3(first, mid, last)
    }
  }

  const partition = (first: number, last: number): [number, number] => {
    const mid = first + ((last - first) >> 1)
    guessMedian(first, mid, last - 1)
    let pfirst = mid
    let plast = pfirst + 1
    while (first < pfirst && !less(arr[pfirst - 1], arr[pfirst]) && !less(arr[pfirst], arr[pfirst - 1])) pfirst -= 1
    while (plast < last && !less(arr[plast], arr[pfirst]) && !less(arr[pfirst], arr[plast])) plast += 1
    let gfirst = plast
    let glast = pfirst
    for (;;) {
      for (; gfirst < last; gfirst += 1) {
        if (less(arr[pfirst], arr[gfirst])) continue
        else if (less(arr[gfirst], arr[pfirst])) break
        else if (plast !== gfirst) {
          swap(plast, gfirst)
          plast += 1
        } else {
          plast += 1
        }
      }
      for (; first < glast; glast -= 1) {
        const glastPrev = glast - 1
        if (less(arr[glastPrev], arr[pfirst])) continue
        else if (less(arr[pfirst], arr[glastPrev])) break
        else {
          pfirst -= 1
          if (pfirst !== glastPrev) swap(pfirst, glastPrev)
        }
      }
      if (glast === first && gfirst === last) return [pfirst, plast]
      if (glast === first) {
        if (plast !== gfirst) swap(pfirst, plast)
        plast += 1
        swap(pfirst, gfirst)
        pfirst += 1
        gfirst += 1
      } else if (gfirst === last) {
        glast -= 1
        pfirst -= 1
        if (glast !== pfirst) swap(glast, pfirst)
        plast -= 1
        swap(pfirst, plast)
      } else {
        glast -= 1
        swap(gfirst, glast)
        gfirst += 1
      }
    }
  }

  const heapSort = (first: number, last: number) => {
    // _Make_heap_unchecked + _Sort_heap_unchecked (max-heap with `less`).
    const n = last - first
    const siftDown = (start: number, end: number) => {
      let root = start
      for (;;) {
        let child = 2 * root + 1
        if (child >= end) break
        if (child + 1 < end && less(arr[first + child], arr[first + child + 1])) child += 1
        if (!less(arr[first + root], arr[first + child])) break
        swap(first + root, first + child)
        root = child
      }
    }
    for (let i = (n >> 1) - 1; i >= 0; i -= 1) siftDown(i, n)
    for (let end = n - 1; end > 0; end -= 1) {
      swap(first, first + end)
      siftDown(0, end)
    }
  }

  const sortUnchecked = (first: number, last: number, ideal: number) => {
    for (;;) {
      if (last - first <= 32) {
        insertionSort(first, last)
        return
      }
      if (ideal <= 0) {
        heapSort(first, last)
        return
      }
      const [mfirst, msecond] = partition(first, last)
      ideal = (ideal >> 1) + (ideal >> 2)
      if (mfirst - first < last - msecond) {
        sortUnchecked(first, mfirst, ideal)
        first = msecond
      } else {
        sortUnchecked(msecond, last, ideal)
        last = mfirst
      }
    }
  }

  sortUnchecked(0, arr.length, arr.length)
  return arr
}
