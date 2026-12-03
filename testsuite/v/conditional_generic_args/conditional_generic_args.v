selection
{
  fill(flag: bool, left: array[u8], right: array[u8]): array[usize]
  {
    let count = if flag { left.size } else { right.size };
    array[usize]::fill(left.size, count)
  }

  identity[T](value: T): T
  {
    value
  }
}

main(): none
{
  var result = 0;
  let left = array[u8]::fill(2);
  let right = array[u8]::fill(3);

  let first = selection::fill(true, left, right);
  if (first.size != 2) | (first(0) != 2) | (first(1) != 2)
  {
    result = result + 1
  }

  let second = selection::fill(false, left, right);
  if (second.size != 2) | (second(0) != 3) | (second(1) != 3)
  {
    result = result + 2
  }

  let count = if false { left.size } else { right.size };
  if selection::identity[usize](count) != 3
  {
    result = result + 4
  }

  let absent = selection::identity[usize | nomatch](if false { left.size });
  let fallback = absent else { right.size };
  if fallback != 3
  {
    result = result + 8
  }

  let present = selection::identity[usize | nomatch](if true { left.size });
  let retained = present else { right.size };
  if retained != 2
  {
    result = result + 16
  }

  ffi::exit_code(result)
}
