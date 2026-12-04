entry
{
  name: string;

  create(name: string): entry
  {
    new { name }
  }
}

box[T]
{
  value: T;

  create(value: T): box[T]
  {
    new { value }
  }
}

check
{
  names(values: array[string]): bool
  {
    (values.size == 2) & (values(0) == "alpha") & (values(1) == "beta")
  }

  entries(): array[entry]
  {
    ::(entry("first"), entry("second"))
  }

  singleton(values: array[entry]): bool
  {
    (values.size == 1) & (values(0).name == "only")
  }

  boxes(values: array[box[i32]]): i32
  {
    values(0).value + values(1).value
  }

  mixed(values: array[any]): i32
  {
    var result: i32 = 0;
    match values(0)
    {
      (value: box[i32]) ->
      {
        if value.value != 7 { result = result + 16 }
        none
      };
    }
    else
    {
      result = result + 32
    }
    match values(1)
    {
      (value: box[u64]) ->
      {
        if value.value != 9 { result = result + 64 }
        none
      };
    }
    else
    {
      result = result + 128
    }
    result
  }
}

main(): none
{
  var result: i32 = 0;
  if !check::names(::("alpha", "beta")) { result = result + 1 }
  let entries = check::entries;
  if (entries(0).name != "first") | (entries(1).name != "second")
  {
    result = result + 2
  }
  if !check::singleton(::(entry("only"))) { result = result + 4 }
  if check::boxes(::(box[i32](2), box[i32](3))) != 5
  {
    result = result + 8
  }
  result = result + check::mixed(::(box[i32](7), box[u64](9)));
  ffi::exit_code result
}
